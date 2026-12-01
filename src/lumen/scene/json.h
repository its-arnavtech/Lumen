// Small strict JSON (RFC 8259) reader for scene files. Standard library only.
//
// Objects keep their key order and reject duplicate keys; every value
// remembers the line and column where it starts so loaders can point at it.
#pragma once

#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace lumen {
namespace json {

class ParseError : public std::runtime_error {
 public:
  ParseError(const std::string& message, int line, int column)
      : std::runtime_error(std::to_string(line) + ":" + std::to_string(column) + ": " + message),
        line_(line),
        column_(column) {}
  int line() const { return line_; }
  int column() const { return column_; }

 private:
  int line_;
  int column_;
};

struct Value {
  enum class Type { Null, Bool, Number, String, Array, Object };

  Type type = Type::Null;
  bool boolean = false;
  double number = 0.0;
  std::string string;
  std::vector<Value> array;
  std::vector<std::pair<std::string, Value>> object;  // insertion order
  int line = 0, column = 0;

  bool is_null() const { return type == Type::Null; }
  bool is_bool() const { return type == Type::Bool; }
  bool is_number() const { return type == Type::Number; }
  bool is_string() const { return type == Type::String; }
  bool is_array() const { return type == Type::Array; }
  bool is_object() const { return type == Type::Object; }

  // Member of an object, or nullptr.
  const Value* find(const std::string& key) const {
    for (const auto& kv : object)
      if (kv.first == key) return &kv.second;
    return nullptr;
  }
};

const char* type_name(Value::Type t);

// Parses one JSON document (trailing whitespace allowed, anything else is an
// error). Throws ParseError with the position of the problem. Nesting deeper
// than 64 levels is rejected.
Value parse(const std::string& text);

// Shortest number formatting (6 to 9 significant digits) that reads back as exactly the same float.
// Throws std::runtime_error for NaN and Inf, which JSON cannot represent.
std::string format_float(float v);

// Escapes and quotes a string.
std::string quote(const std::string& s);

}  // namespace json
}  // namespace lumen
