// Tiny command-line parser shared by the apps: --key value, --key=value and --flag.
#pragma once

#include <cstdio>
#include <cstdlib>
#include <map>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

namespace lumen_cli {

class Args {
 public:
  // `flags` lists options that take no value.
  Args(int argc, char** argv, const std::set<std::string>& flags) {
    for (int i = 1; i < argc; ++i) {
      std::string a = argv[i];
      if (a.rfind("--", 0) != 0) {
        positional_.push_back(a);
        continue;
      }
      a = a.substr(2);
      const size_t eq = a.find('=');
      if (eq != std::string::npos) {
        values_[a.substr(0, eq)] = a.substr(eq + 1);
      } else if (flags.count(a)) {
        values_[a] = "1";
      } else {
        if (i + 1 >= argc) throw std::runtime_error("missing value for --" + a);
        values_[a] = argv[++i];
      }
    }
  }

  bool has(const std::string& k) const { return values_.count(k) != 0; }
  std::string str(const std::string& k, const std::string& def = "") const {
    auto it = values_.find(k);
    return it == values_.end() ? def : it->second;
  }
  long long integer(const std::string& k, long long def) const {
    auto it = values_.find(k);
    return it == values_.end() ? def : std::stoll(it->second);
  }
  double real(const std::string& k, double def) const {
    auto it = values_.find(k);
    return it == values_.end() ? def : std::stod(it->second);
  }
  const std::vector<std::string>& positional() const { return positional_; }

 private:
  std::map<std::string, std::string> values_;
  std::vector<std::string> positional_;
};

// "512x384" -> (512, 384); "256" -> (256, 256).
inline void parse_resolution(const std::string& s, int& w, int& h) {
  const size_t x = s.find('x');
  if (x == std::string::npos) {
    w = h = std::stoi(s);
  } else {
    w = std::stoi(s.substr(0, x));
    h = std::stoi(s.substr(x + 1));
  }
  if (w <= 0 || h <= 0) throw std::runtime_error("bad resolution " + s);
}

}  // namespace lumen_cli
