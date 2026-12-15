#include "lexer.h"

#include <algorithm>
#include <cctype>
#include <utility>

namespace ArabScript {

Lexer::Lexer(const std::string &p_source) :
        source(p_source) {
    indentation_stack.push_back(0);
}

const std::vector<LexerError> &Lexer::get_errors() const {
    return errors;
}

bool Lexer::is_at_end() const {
    return position >= source.size();
}

char Lexer::peek(std::size_t p_offset) const {
    const std::size_t index = position + p_offset;
    return index < source.size() ? source[index] : '\0';
}

char Lexer::advance() {
    if (is_at_end()) {
        return '\0';
    }
    const char result = source[position++];
    ++column;
    return result;
}

bool Lexer::match(char p_expected) {
    if (is_at_end() || source[position] != p_expected) {
        return false;
    }
    advance();
    return true;
}

void Lexer::add_token(TokenType p_type, const std::string &p_lexeme) {
    tokens.push_back({ p_type, p_lexeme, line, column });
}

void Lexer::add_error(const std::string &p_message) {
    errors.push_back({ p_message, line, column });
}

bool Lexer::is_ascii_alpha(char p_char) {
    return (p_char >= 'a' && p_char <= 'z') ||
            (p_char >= 'A' && p_char <= 'Z') ||
            p_char == '_';
}

bool Lexer::is_ascii_digit(char p_char) {
    return p_char >= '0' && p_char <= '9';
}

// UTF-8 Arabic letters occupy bytes >= 0x80. This first lexer version
// groups UTF-8 bytes into identifiers; full Unicode normalization,
// Arabic shaping and bidirectional editor support are separate tasks.
bool Lexer::is_identifier_byte(unsigned char p_byte) {
    return p_byte >= 0x80 || is_ascii_alpha(static_cast<char>(p_byte)) ||
            (p_byte >= '0' && p_byte <= '9');
}

bool Lexer::is_keyword(const std::string &p_word) {
    static const char *keywords[] = {
        "متغير", "ثابت", "دالة", "إذا", "وإلا", "وإلا_إذا",
        "لكل", "طالما", "أرجع", "صحيح", "خطأ", "فارغ",
        "يرث", "إشارة", "انتظر"
    };

    for (const char *keyword : keywords) {
        if (p_word == keyword) {
            return true;
        }
    }
    return false;
}

void Lexer::handle_indentation() {
    std::size_t spaces = 0;
    while (peek() == ' ' || peek() == '\t') {
        spaces += peek() == '\t' ? 4 : 1;
        advance();
    }

    // Blank lines and comments do not affect indentation.
    if (peek() == '\n' || peek() == '\r' || peek() == '#' || is_at_end()) {
        return;
    }

    const std::size_t current = indentation_stack.back();
    if (spaces > current) {
        indentation_stack.push_back(spaces);
        add_token(TokenType::INDENT, "");
    } else if (spaces < current) {
        while (indentation_stack.size() > 1 && spaces < indentation_stack.back()) {
            indentation_stack.pop_back();
            add_token(TokenType::DEDENT, "");
        }
        if (spaces != indentation_stack.back()) {
            add_error("مستوى المسافة البادئة غير متطابق");
        }
    }
}

void Lexer::scan_number() {
    const std::size_t start = position;
    while (is_ascii_digit(peek())) {
        advance();
    }

    bool is_float = false;
    if (peek() == '.' && is_ascii_digit(peek(1))) {
        is_float = true;
        advance();
        while (is_ascii_digit(peek())) {
            advance();
        }
    }

    add_token(is_float ? TokenType::FLOAT : TokenType::INTEGER,
            source.substr(start, position - start));
}

void Lexer::scan_string() {
    const std::size_t start = position - 1;
    while (!is_at_end() && peek() != '"') {
        if (peek() == '\n') {
            add_error("سلسلة نصية غير مغلقة");
            return;
        }
        if (peek() == '\\' && peek(1) != '\0') {
            advance();
        }
        advance();
    }

    if (is_at_end()) {
        add_error("سلسلة نصية غير مغلقة");
        return;
    }

    advance(); // Closing quote.
    add_token(TokenType::STRING, source.substr(start, position - start));
}

void Lexer::scan_identifier() {
    const std::size_t start = position;
    while (!is_at_end() && is_identifier_byte(static_cast<unsigned char>(peek()))) {
        advance();
    }

    const std::string word = source.substr(start, position - start);
    add_token(is_keyword(word) ? TokenType::KEYWORD : TokenType::IDENTIFIER, word);
}

void Lexer::scan_token() {
    const char c = advance();

    switch (c) {
        case ' ':
        case '\t':
        case '\r':
            break;
        case '\n':
            add_token(TokenType::NEWLINE, "\\n");
            ++line;
            column = 1;
            handle_indentation();
            break;
        case '#':
            while (!is_at_end() && peek() != '\n') {
                advance();
            }
            break;
        case '"':
            scan_string();
            break;
        case ':':
            add_token(TokenType::COLON, ":");
            break;
        case ',':
            add_token(TokenType::COMMA, ",");
            break;
        case '(':
            add_token(TokenType::LEFT_PAREN, "(");
            break;
        case ')':
            add_token(TokenType::RIGHT_PAREN, ")");
            break;
        case '+':
        case '-':
        case '*':
        case '/':
        case '=':
        case '!':
        case '<':
        case '>': {
            std::string op(1, c);
            if (peek() == '=') {
                op += advance();
            }
            add_token(TokenType::OPERATOR, op);
        } break;
        default:
            if (is_ascii_digit(c)) {
                --position;
                --column;
                scan_number();
            } else if (is_ascii_alpha(c) || static_cast<unsigned char>(c) >= 0x80) {
                --position;
                --column;
                scan_identifier();
            } else {
                add_error("رمز غير معروف في اللغة العربية");
                add_token(TokenType::INVALID, std::string(1, c));
            }
            break;
    }
}

std::vector<Token> Lexer::tokenize() {
    tokens.clear();
    errors.clear();
    position = 0;
    line = 1;
    column = 1;
    indentation_stack.clear();
    indentation_stack.push_back(0);

    while (!is_at_end()) {
        scan_token();
    }

    while (indentation_stack.size() > 1) {
        indentation_stack.pop_back();
        add_token(TokenType::DEDENT, "");
    }

    add_token(TokenType::END_OF_FILE, "");
    return tokens;
}

} // namespace ArabScript
