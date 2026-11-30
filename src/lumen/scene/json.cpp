#include "lumen/scene/json.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace lumen {
namespace json {

const char* type_name(Value::Type t) {
  switch (t) {
    case Value::Type::Null: return "null";
    case Value::Type::Bool: return "a boolean";
    case Value::Type::Number: return "a number";
    case Value::Type::String: return "a string";
    case Value::Type::Array: return "an array";
    case Value::Type::Object: return "an object";
  }
  return "?";
}

namespace {

constexpr int kMaxDepth = 64;

class Parser {
 public:
  explicit Parser(const std::string& text) : s_(text) {}

  Value parse_document() {
    skip_ws();
    if (eof()) fail("empty document");
    Value v = parse_value(0);
    skip_ws();
    if (!eof()) fail("unexpected data after the JSON document");
    return v;
  }

 private:
  const std::string& s_;
  size_t i_ = 0;
  int line_ = 1;
  int col_ = 1;

  bool eof() const { return i_ >= s_.size(); }
  char peek() const { return s_[i_]; }

  char get() {
    const char c = s_[i_++];
    if (c == '\n') {
      ++line_;
      col_ = 1;
    } else {
      ++col_;
    }
    return c;
  }

  [[noreturn]] void fail(const std::string& msg) const { throw ParseError(msg, line_, col_); }

  void skip_ws() {
    while (!eof() && (peek() == ' ' || peek() == '\t' || peek() == '\n' || peek() == '\r')) get();
  }

  void expect(char c, const char* what) {
    if (eof() || peek() != c) fail(std::string("expected ") + what);
    get();
  }

  Value parse_value(int depth) {
    if (depth > kMaxDepth) fail("nesting is deeper than 64 levels");
    if (eof()) fail("unexpected end of input, expected a value");
    Value v;
    v.line = line_;
    v.column = col_;
    const char c = peek();
    if (c == '{') {
      parse_object(v, depth);
    } else if (c == '[') {
      parse_array(v, depth);
    } else if (c == '"') {
      v.type = Value::Type::String;
      v.string = parse_string();
    } else if (c == 't') {
      literal("true");
      v.type = Value::Type::Bool;
      v.boolean = true;
    } else if (c == 'f') {
      literal("false");
      v.type = Value::Type::Bool;
      v.boolean = false;
    } else if (c == 'n') {
      literal("null");
      v.type = Value::Type::Null;
    } else if (c == '-' || (c >= '0' && c <= '9')) {
      v.type = Value::Type::Number;
      v.number = parse_number();
    } else {
      fail(std::string("unexpected character '") + c + "', expected a value");
    }
    return v;
  }

  void literal(const char* word) {
    for (const char* p = word; *p; ++p) {
      if (eof() || peek() != *p) fail(std::string("invalid literal, expected '") + word + "'");
      get();
    }
  }

  double parse_number() {
    const size_t start = i_;
    if (peek() == '-') get();
    if (eof()) fail("incomplete number");
    if (peek() == '0') {
      get();
    } else if (peek() >= '1' && peek() <= '9') {
      while (!eof() && peek() >= '0' && peek() <= '9') get();
    } else {
      fail("invalid number");
    }
    if (!eof() && peek() == '.') {
      get();
      if (eof() || peek() < '0' || peek() > '9') fail("digits expected after the decimal point");
      while (!eof() && peek() >= '0' && peek() <= '9') get();
    }
    if (!eof() && (peek() == 'e' || peek() == 'E')) {
      get();
      if (!eof() && (peek() == '+' || peek() == '-')) get();
      if (eof() || peek() < '0' || peek() > '9') fail("digits expected in the exponent");
      while (!eof() && peek() >= '0' && peek() <= '9') get();
    }
    const std::string token = s_.substr(start, i_ - start);
    const double v = std::strtod(token.c_str(), nullptr);
    if (!std::isfinite(v)) fail("number out of range");
    return v;
  }

  static void append_utf8(std::string& out, unsigned cp) {
    if (cp < 0x80) {
      out += static_cast<char>(cp);
    } else if (cp < 0x800) {
      out += static_cast<char>(0xC0 | (cp >> 6));
      out += static_cast<char>(0x80 | (cp & 0x3F));
    } else if (cp < 0x10000) {
      out += static_cast<char>(0xE0 | (cp >> 12));
      out += static_cast<char>(0x80 | ((cp >> 6) & 0x3F));
      out += static_cast<char>(0x80 | (cp & 0x3F));
    } else {
      out += static_cast<char>(0xF0 | (cp >> 18));
      out += static_cast<char>(0x80 | ((cp >> 12) & 0x3F));
      out += static_cast<char>(0x80 | ((cp >> 6) & 0x3F));
      out += static_cast<char>(0x80 | (cp & 0x3F));
    }
  }

  unsigned parse_hex4() {
    unsigned v = 0;
    for (int k = 0; k < 4; ++k) {
      if (eof()) fail("incomplete \\u escape");
      const char c = get();
      v <<= 4;
      if (c >= '0' && c <= '9') v |= static_cast<unsigned>(c - '0');
      else if (c >= 'a' && c <= 'f') v |= static_cast<unsigned>(c - 'a' + 10);
      else if (c >= 'A' && c <= 'F') v |= static_cast<unsigned>(c - 'A' + 10);
      else fail("invalid hex digit in \\u escape");
    }
    return v;
  }

  std::string parse_string() {
    get();  // opening quote
    std::string out;
    for (;;) {
      if (eof()) fail("unterminated string");
      const unsigned char c = static_cast<unsigned char>(get());
      if (c == '"') break;
      if (c < 0x20) fail("control character in string");
      if (c != '\\') {
        out += static_cast<char>(c);
        continue;
      }
      if (eof()) fail("unterminated escape");
      const char e = get();
      switch (e) {
        case '"': out += '"'; break;
        case '\\': out += '\\'; break;
        case '/': out += '/'; break;
        case 'b': out += '\b'; break;
        case 'f': out += '\f'; break;
        case 'n': out += '\n'; break;
        case 'r': out += '\r'; break;
        case 't': out += '\t'; break;
        case 'u': {
          unsigned cp = parse_hex4();
          if (cp >= 0xD800 && cp <= 0xDBFF) {
            if (eof() || get() != '\\' || eof() || get() != 'u') fail("high surrogate without a low surrogate");
            const unsigned lo = parse_hex4();
            if (lo < 0xDC00 || lo > 0xDFFF) fail("invalid low surrogate");
            cp = 0x10000 + ((cp - 0xD800) << 10) + (lo - 0xDC00);
          } else if (cp >= 0xDC00 && cp <= 0xDFFF) {
            fail("unpaired low surrogate");
          }
          append_utf8(out, cp);
          break;
        }
        default: fail(std::string("invalid escape '\\") + e + "'");
      }
    }
    return out;
  }

  void parse_array(Value& v, int depth) {
    v.type = Value::Type::Array;
    get();  // [
    skip_ws();
    if (!eof() && peek() == ']') {
      get();
      return;
    }
    for (;;) {
      skip_ws();
      v.array.push_back(parse_value(depth + 1));
      skip_ws();
      if (eof()) fail("unterminated array");
      if (peek() == ',') {
        get();
        continue;
      }
      expect(']', "',' or ']'");
      return;
    }
  }

  void parse_object(Value& v, int depth) {
    v.type = Value::Type::Object;
    get();  // {
    skip_ws();
    if (!eof() && peek() == '}') {
      get();
      return;
    }
    for (;;) {
      skip_ws();
      if (eof() || peek() != '"') fail("expected a string key");
      const int key_line = line_, key_col = col_;
      std::string key = parse_string();
      for (const auto& kv : v.object)
        if (kv.first == key) throw ParseError("duplicate key \"" + key + "\"", key_line, key_col);
      skip_ws();
      expect(':', "':' after the key");
      skip_ws();
      v.object.emplace_back(std::move(key), parse_value(depth + 1));
      skip_ws();
      if (eof()) fail("unterminated object");
      if (peek() == ',') {
        get();
        continue;
      }
      expect('}', "',' or '}'");
      return;
    }
  }
};

}  // namespace

Value parse(const std::string& text) {
  // Tolerate a UTF-8 byte order mark: some Windows editors add one.
  const std::string* src = &text;
  std::string stripped;
  if (text.size() >= 3 && static_cast<unsigned char>(text[0]) == 0xEF && static_cast<unsigned char>(text[1]) == 0xBB &&
      static_cast<unsigned char>(text[2]) == 0xBF) {
    stripped = text.substr(3);
    src = &stripped;
  }
  Parser p(*src);
  return p.parse_document();
}

std::string format_float(float v) {
  if (!std::isfinite(v)) throw std::runtime_error("cannot write a non-finite number to JSON");
  // Shortest representation that reads back as the same float (6 to 9 digits).
  char buf[32];
  for (int digits = 6; digits <= 9; ++digits) {
    std::snprintf(buf, sizeof(buf), "%.*g", digits, static_cast<double>(v));
    if (static_cast<float>(std::strtod(buf, nullptr)) == v) break;
  }
  return buf;
}

std::string quote(const std::string& s) {
  std::string out = "\"";
  for (unsigned char c : s) {
    switch (c) {
      case '"': out += "\\\""; break;
      case '\\': out += "\\\\"; break;
      case '\n': out += "\\n"; break;
      case '\r': out += "\\r"; break;
      case '\t': out += "\\t"; break;
      default:
        if (c < 0x20) {
          char buf[8];
          std::snprintf(buf, sizeof(buf), "\\u%04x", c);
          out += buf;
        } else {
          out += static_cast<char>(c);
        }
    }
  }
  out += '"';
  return out;
}

}  // namespace json
}  // namespace lumen
