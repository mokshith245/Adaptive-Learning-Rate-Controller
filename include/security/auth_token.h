#pragma once

#include <string>
#include <vector>
#include <cstdint>
#include <chrono>

namespace alrc {

class AuthToken {
public:
    using Bytes = std::vector<uint8_t>;

    struct TokenData {
        std::string subject;
        int64_t issued_at;
        int64_t expires_at;
        std::string signature_hex;
    };

    // Generate HMAC-SHA256 key
    static Bytes generateSecret();

    // Issue a token: payload = "subject|issued_at|expires_at"
    // Returns base64-like hex-encoded "payload.signature"
    static std::string issue(const std::string& subject,
                             const Bytes& secret,
                             size_t lifetime_sec = 3600);

    // Validate: checks signature + expiry
    static bool validate(const std::string& token, const Bytes& secret);

    // Parse token (does NOT validate signature)
    static TokenData parse(const std::string& token);

private:
    static std::string hmacSHA256(const std::string& data, const Bytes& secret);
};

} // namespace alrc
