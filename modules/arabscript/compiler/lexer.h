#ifndef ARABICSCRIPT_LEXER_H
#define ARABICSCRIPT_LEXER_H

#include <cstddef>
#include <string>
#include <vector>

namespace ArabScript {

enum class TokenType {
    KEYWORD,
    IDENTIFIER,
    INTEGER,
    FLOAT,
    STRING,
    OPERATOR,
    COLON,
    COMMA,
    LEFT_PAREN,
    RIGHT_PAREN,
    NEWLINE,
    INDENT,
    DEDENT,
    END_OF_FILE,
    INVALID
};

struct Token {
    TokenType type = TokenType::INVALID;
    std::string lexeme;
    std::size_t line = 1;
    std::size_t column = 1;
};

struct LexerError {
    std::string message;
    std::size_t line = 1;
    std::size_t column = 1;
};

class Lexer {
public:
    explicit Lexer(const std::string &p_source);

    std::vector<Token> tokenize();
    const std::vector<LexerError> &get_errors() const;

private:
    const std::string source;
    std::size_t position = 0;
    std::size_t line = 1;
    std::size_t column = 1;
    std::vector<Token> tokens;
    std::vector<LexerError> errors;
    std::vector<std::size_t> indentation_stack;

    bool is_at_end() const;
    char peek(std::size_t p_offset = 0) const;
    char advance();
    bool match(char p_expected);
    void add_token(TokenType p_type, const std::string &p_lexeme);
    void add_error(const std::string &p_message);
    void scan_token();
    void scan_number();
    void scan_string();
    void scan_identifier();
    void handle_indentation();
    static bool is_ascii_alpha(char p_char);
    static bool is_ascii_digit(char p_char);
    static bool is_identifier_byte(unsigned char p_byte);
    static bool is_keyword(const std::string &p_word);
};

} // namespace ArabScript

#endif // ARABICSCRIPT_LEXER_H
