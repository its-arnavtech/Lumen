// Minimal dependency-free unit test framework.
//
//   TEST(group, name) { CHECK(x == 1); CHECK_NEAR(a, b, 1e-6); }
//
// The runner accepts an optional substring filter: `lumen_tests core.` runs
// every test whose "group.name" contains "core.".
#pragma once

#include <cmath>
#include <cstdio>
#include <cstring>
#include <exception>
#include <functional>
#include <string>
#include <vector>

namespace lumen_test {

struct TestCase {
  std::string name;
  std::function<void()> fn;
};

inline std::vector<TestCase>& registry() {
  static std::vector<TestCase> tests;
  return tests;
}

inline int& failures() {
  static int count = 0;
  return count;
}

struct Registrar {
  Registrar(const char* group, const char* name, std::function<void()> fn) {
    registry().push_back({std::string(group) + "." + name, std::move(fn)});
  }
};

inline void report_failure(const char* file, int line, const std::string& msg) {
  std::printf("    FAIL %s:%d: %s\n", file, line, msg.c_str());
  ++failures();
}

inline int run_all(int argc, char** argv) {
  const char* filter = argc > 1 ? argv[1] : "";
  int run = 0, failed_tests = 0;
  for (const auto& t : registry()) {
    if (filter[0] && t.name.find(filter) == std::string::npos) continue;
    const int before = failures();
    std::printf("[ RUN  ] %s\n", t.name.c_str());
    std::fflush(stdout);
    try {
      t.fn();
    } catch (const std::exception& e) {  // an escaping exception fails the test instead of aborting the run
      report_failure(__FILE__, __LINE__, std::string("uncaught exception: ") + e.what());
    } catch (...) {
      report_failure(__FILE__, __LINE__, "uncaught non-standard exception");
    }
    ++run;
    if (failures() != before) {
      ++failed_tests;
      std::printf("[ FAIL ] %s\n", t.name.c_str());
    } else {
      std::printf("[  OK  ] %s\n", t.name.c_str());
    }
  }
  std::printf("%d test(s) run, %d failed\n", run, failed_tests);
  if (run == 0) {
    std::printf("no tests matched filter '%s'\n", filter);
    return 1;
  }
  return failed_tests == 0 ? 0 : 1;
}

}  // namespace lumen_test

#define LT_CONCAT_(a, b) a##b
#define LT_CONCAT(a, b) LT_CONCAT_(a, b)

#define TEST(group, name)                                                              \
  static void LT_CONCAT(test_fn_, LT_CONCAT(group, LT_CONCAT(_, name)))();             \
  static lumen_test::Registrar LT_CONCAT(test_reg_, LT_CONCAT(group, LT_CONCAT(_, name)))( \
      #group, #name, &LT_CONCAT(test_fn_, LT_CONCAT(group, LT_CONCAT(_, name))));       \
  static void LT_CONCAT(test_fn_, LT_CONCAT(group, LT_CONCAT(_, name)))()

#define CHECK(cond)                                                       \
  do {                                                                    \
    if (!(cond)) lumen_test::report_failure(__FILE__, __LINE__, #cond);   \
  } while (0)

#define CHECK_NEAR(a, b, tol)                                                          \
  do {                                                                                 \
    const double lt_a_ = static_cast<double>(a), lt_b_ = static_cast<double>(b);       \
    if (!(std::fabs(lt_a_ - lt_b_) <= static_cast<double>(tol))) {                     \
      char lt_buf_[256];                                                               \
      std::snprintf(lt_buf_, sizeof(lt_buf_), "%s = %.9g, %s = %.9g, tol %.3g", #a,     \
                    lt_a_, #b, lt_b_, static_cast<double>(tol));                       \
      lumen_test::report_failure(__FILE__, __LINE__, lt_buf_);                         \
    }                                                                                  \
  } while (0)

#define CHECK_MSG(cond, msg)                                                        \
  do {                                                                              \
    if (!(cond)) lumen_test::report_failure(__FILE__, __LINE__, std::string(#cond) + " : " + (msg)); \
  } while (0)
