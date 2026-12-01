// lumen_live: interactive viewer with in-process denoising (FR-19, stretch). Windows (Win32 + GDI).
//
//   lumen_live --scene demo --res 640x480 --denoise models/lumen_unet.lwt
//
// Every frame renders 1 sample per pixel on the GPU and runs the learned denoiser on it; while the
// camera stands still the samples accumulate (progressive rendering) and the denoiser sees the
// running mean. Controls:
//   left drag   orbit around the look-at point        wheel   dolly in/out
//   D           denoiser on/off                       A       accumulation on/off
//   1 2 3 4     beauty / albedo / normal / depth      S       save a PNG (lumen_live_NNN.png)
//   R           reset the camera                      Esc     quit
// The title bar shows samples per pixel, render and denoise milliseconds and frames per second.
//
// --frames N --screenshot PATH runs N frames without a window and writes the last one (tests, CI).
#include <windows.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <memory>
#include <string>
#include <vector>

#include "cli.h"
#include "lumen/denoise/weights.h"
#include "lumen/gpu/denoise_gpu.h"
#include "lumen/gpu/gpu_render.h"
#include "lumen/io/png.h"
#include "lumen/scene/loader.h"

using namespace lumen;

namespace {

enum class View { kBeauty, kAlbedo, kNormal, kDepth };

struct Orbit {
  Vec3 target;
  float yaw = 0.f, pitch = 0.f, radius = 1.f, vfov_tan = 0.36397f;
  static Orbit from(const Camera& c, const Vec3& target) {
    Orbit o;
    o.target = target;
    const Vec3 d = c.position - target;
    o.radius = std::max(length(d), 1e-3f);
    o.yaw = std::atan2(d.x, d.z);
    o.pitch = std::asin(std::clamp(d.y / o.radius, -1.f, 1.f));
    o.vfov_tan = c.tan_half_fov;
    return o;
  }
  Camera camera(const Camera& base) const {
    const Vec3 pos = target + Vec3(std::sin(yaw) * std::cos(pitch), std::sin(pitch), std::cos(yaw) * std::cos(pitch)) * radius;
    Camera c = Camera::look_at(pos, target, Vec3(0.f, 1.f, 0.f), 2.f * std::atan(vfov_tan) * 180.f / kPi);
    c.lens_radius = base.lens_radius;
    if (base.lens_radius > 0.f) c.focus_distance = radius;
    return c;
  }
};

class Live {
 public:
  Live(Scene& scene, int w, int h, std::unique_ptr<denoise::Network> net)
      : scene_(scene), w_(w), h_(h), renderer_(scene), base_(scene.camera) {
    // Orbit the scene camera's own look-at point (Camera::look_at sets focus_distance to it).
    const Vec3 target = scene.camera.position + scene.camera.forward * scene.camera.focus_distance;
    home_ = orbit_ = Orbit::from(scene.camera, target);
    if (net) denoiser_.reset(new gpu::Denoiser(*net));
    denoise_on_ = static_cast<bool>(denoiser_);
    accum_.assign(static_cast<size_t>(w) * h * 3, 0.f);
    pixels_.assign(static_cast<size_t>(w) * h, 0u);
    camera_changed();
  }

  void camera_changed() {
    renderer_.set_camera(orbit_.camera(base_));
    spp_ = 0;
    aov_dirty_ = true;
  }
  void orbit(float dx, float dy) {
    orbit_.yaw -= dx * 0.008f;
    orbit_.pitch = std::clamp(orbit_.pitch + dy * 0.008f, -1.45f, 1.45f);
    camera_changed();
  }
  void dolly(float steps) {
    orbit_.radius = std::clamp(orbit_.radius * std::pow(0.9f, steps), 0.05f, 1000.f);
    camera_changed();
  }
  void reset() {
    orbit_ = home_;
    camera_changed();
  }
  void toggle_denoise() { denoise_on_ = denoiser_ && !denoise_on_; }
  void toggle_accumulate() {
    accumulate_ = !accumulate_;
    spp_ = 0;
  }
  void set_view(View v) { view_ = v; }

  // One frame: render 1 spp, accumulate, (re)render guides when needed, denoise, tonemap.
  void step() {
    RenderSettings s;
    s.width = static_cast<uint32_t>(w_);
    s.height = static_cast<uint32_t>(h_);
    s.spp = 1;
    s.seed = frame_++;
    const RenderStats st = renderer_.render(s, fb_);
    render_ms_ = st.milliseconds;
    if (aov_dirty_) {
      RenderSettings sa = s;
      sa.spp = 16;
      sa.seed = 1022;
      renderer_.render_aov(sa, guides_);
      aov_dirty_ = false;
    }
    if (!accumulate_) spp_ = 0;
    const float wnew = 1.f / static_cast<float>(spp_ + 1);
    for (size_t i = 0; i < accum_.size(); ++i) accum_[i] += (fb_.beauty[i] - accum_[i]) * wnew;
    ++spp_;
    denoise_ms_ = 0.0;
    const std::vector<float>* show = &accum_;
    if (view_ == View::kBeauty && denoise_on_) {
      Framebuffer in;
      in.width = w_;
      in.height = h_;
      in.beauty = accum_;
      in.albedo = guides_.albedo;
      in.normal = guides_.normal;
      in.depth = guides_.depth;
      denoise_ms_ = denoiser_->denoise(in, denoised_).milliseconds;
      show = &denoised_;
    }
    std::vector<uint8_t> rgb;
    const size_t n = static_cast<size_t>(w_) * h_;
    switch (view_) {
      case View::kBeauty: rgb = tonemap_srgb8(show->data(), n, 0.f); break;
      case View::kAlbedo: rgb = tonemap_srgb8(guides_.albedo.data(), n, 0.f); break;
      case View::kNormal: rgb = normals_to_rgb8(guides_.normal.data(), n); break;
      case View::kDepth: rgb = grey_to_rgb8(guides_.depth.data(), n); break;
    }
    rgb8_ = rgb;
    for (size_t i = 0; i < n; ++i)
      pixels_[i] = (static_cast<uint32_t>(rgb[3 * i]) << 16) | (static_cast<uint32_t>(rgb[3 * i + 1]) << 8) | rgb[3 * i + 2];
  }

  void save(const std::string& path) const {
    if (!write_png_rgb8(path, w_, h_, rgb8_.data())) throw std::runtime_error("cannot write " + path);
  }

  std::string status(double fps) const {
    char buf[256];
    std::snprintf(buf, sizeof buf, "Lumen live | %s | %dx%d | %u spp | render %.2f ms | denoise %s | %.0f fps",
                  scene_.name.c_str(), w_, h_, spp_, render_ms_,
                  denoise_on_ ? (std::to_string(denoise_ms_).substr(0, 4) + " ms").c_str() : "off", fps);
    return buf;
  }

  int width() const { return w_; }
  int height() const { return h_; }
  const uint32_t* pixels() const { return pixels_.data(); }

 private:
  Scene& scene_;
  int w_, h_;
  gpu::GpuRenderer renderer_;
  Camera base_;
  Orbit orbit_, home_;
  std::unique_ptr<gpu::Denoiser> denoiser_;
  bool denoise_on_ = false, accumulate_ = true, aov_dirty_ = true;
  View view_ = View::kBeauty;
  uint32_t frame_ = 0, spp_ = 0;
  Framebuffer fb_, guides_;
  std::vector<float> accum_, denoised_;
  std::vector<uint32_t> pixels_;
  std::vector<uint8_t> rgb8_;
  double render_ms_ = 0.0, denoise_ms_ = 0.0;
};

Live* g_live = nullptr;
bool g_dragging = false;
POINT g_last{};
int g_shots = 0;

LRESULT CALLBACK wnd_proc(HWND hwnd, UINT msg, WPARAM wp, LPARAM lp) {
  switch (msg) {
    case WM_LBUTTONDOWN:
      g_dragging = true;
      g_last = {static_cast<short>(LOWORD(lp)), static_cast<short>(HIWORD(lp))};
      SetCapture(hwnd);
      return 0;
    case WM_LBUTTONUP:
      g_dragging = false;
      ReleaseCapture();
      return 0;
    case WM_MOUSEMOVE:
      if (g_dragging && g_live) {
        const POINT p{static_cast<short>(LOWORD(lp)), static_cast<short>(HIWORD(lp))};
        g_live->orbit(static_cast<float>(p.x - g_last.x), static_cast<float>(p.y - g_last.y));
        g_last = p;
      }
      return 0;
    case WM_MOUSEWHEEL:
      if (g_live) g_live->dolly(GET_WHEEL_DELTA_WPARAM(wp) / 120.f);
      return 0;
    case WM_KEYDOWN:
      if (!g_live) return 0;
      switch (wp) {
        case VK_ESCAPE: DestroyWindow(hwnd); break;
        case 'D': g_live->toggle_denoise(); break;
        case 'A': g_live->toggle_accumulate(); break;
        case 'R': g_live->reset(); break;
        case '1': g_live->set_view(View::kBeauty); break;
        case '2': g_live->set_view(View::kAlbedo); break;
        case '3': g_live->set_view(View::kNormal); break;
        case '4': g_live->set_view(View::kDepth); break;
        case 'S': {
          char name[64];
          std::snprintf(name, sizeof name, "lumen_live_%03d.png", g_shots++);
          g_live->save(name);
          break;
        }
      }
      return 0;
    case WM_DESTROY:
      PostQuitMessage(0);
      return 0;
  }
  return DefWindowProcW(hwnd, msg, wp, lp);
}

void present(HWND hwnd, const Live& live) {
  BITMAPINFO bi{};
  bi.bmiHeader.biSize = sizeof(BITMAPINFOHEADER);
  bi.bmiHeader.biWidth = live.width();
  bi.bmiHeader.biHeight = -live.height();  // top-down
  bi.bmiHeader.biPlanes = 1;
  bi.bmiHeader.biBitCount = 32;
  bi.bmiHeader.biCompression = BI_RGB;
  HDC dc = GetDC(hwnd);
  RECT r;
  GetClientRect(hwnd, &r);
  StretchDIBits(dc, 0, 0, r.right, r.bottom, 0, 0, live.width(), live.height(), live.pixels(), &bi, DIB_RGB_COLORS,
                SRCCOPY);
  ReleaseDC(hwnd, dc);
}

}  // namespace

int main(int argc, char** argv) {
  try {
    lumen_cli::Args args(argc, argv, {"help"});
    if (args.has("help")) {
      std::printf(
          "usage: lumen_live [--scene demo] [--res 640x480] [--denoise M.lwt]\n"
          "                  [--frames N --screenshot PATH]   (headless: N frames, write the last)\n");
      return 0;
    }
    if (!gpu::available()) throw std::runtime_error("lumen_live needs a CUDA GPU");
    int w = 640, h = 480;
    if (args.has("res")) lumen_cli::parse_resolution(args.str("res"), w, h);
    Scene scene = load_scene(args.str("scene", "demo"));
    scene.build_bvh();
    std::unique_ptr<denoise::Network> net;
    if (args.has("denoise")) net.reset(new denoise::Network(denoise::load_weights(args.str("denoise"))));
    Live live(scene, w, h, std::move(net));

    if (args.has("frames")) {  // headless
      const long long n = args.integer("frames", 1);
      const auto t0 = std::chrono::steady_clock::now();
      for (long long i = 0; i < n; ++i) live.step();
      const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
      std::printf("%s\n", live.status(static_cast<double>(n) / s).c_str());
      if (args.has("screenshot")) live.save(args.str("screenshot"));
      return 0;
    }

    g_live = &live;
    HINSTANCE inst = GetModuleHandleW(nullptr);
    WNDCLASSW wc{};
    wc.lpfnWndProc = wnd_proc;
    wc.hInstance = inst;
    wc.hCursor = LoadCursor(nullptr, IDC_ARROW);
    wc.lpszClassName = L"LumenLive";
    RegisterClassW(&wc);
    RECT r{0, 0, w, h};
    AdjustWindowRect(&r, WS_OVERLAPPEDWINDOW, FALSE);
    HWND hwnd = CreateWindowW(L"LumenLive", L"Lumen live", WS_OVERLAPPEDWINDOW | WS_VISIBLE, CW_USEDEFAULT, CW_USEDEFAULT,
                              r.right - r.left, r.bottom - r.top, nullptr, nullptr, inst, nullptr);
    if (!hwnd) throw std::runtime_error("cannot create the window");

    MSG msg{};
    auto last_title = std::chrono::steady_clock::now();
    int frames_since = 0;
    for (;;) {
      while (PeekMessageW(&msg, nullptr, 0, 0, PM_REMOVE)) {
        if (msg.message == WM_QUIT) return 0;
        TranslateMessage(&msg);
        DispatchMessageW(&msg);
      }
      live.step();
      present(hwnd, live);
      ++frames_since;
      const auto now = std::chrono::steady_clock::now();
      const double dt = std::chrono::duration<double>(now - last_title).count();
      if (dt > 0.5) {
        const std::string t = live.status(frames_since / dt);
        SetWindowTextA(hwnd, t.c_str());
        last_title = now;
        frames_since = 0;
      }
    }
  } catch (const std::exception& e) {
    std::fprintf(stderr, "error: %s\n", e.what());
    return 1;
  }
}
