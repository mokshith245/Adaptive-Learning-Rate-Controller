#include "security/auth_token.h"
#include <openssl/hmac.h>
#include <openssl/rand.h>
#include <openssl/evp.h>
#include <sstream>
#include <iomanip>
#include <stdexcept>

namespace alrc {

AuthToken::Bytes AuthToken::generateSecret() {
    Bytes secret(32);
    if (RAND_bytes(secret.data(), 32) != 1) {
        throw std::runtime_error("Failed to generate secret");
    }
    return secret;
}

std::string AuthToken::hmacSHA256(const std::string& data, const Bytes& secret) {
    unsigned char result[EVP_MAX_MD_SIZE];
    unsigned int len = 0;

    HMAC(EVP_sha256(), secret.data(), static_cast<int>(secret.size()),
         reinterpret_cast<const unsigned char*>(data.data()),
         data.size(), result, &len);

    std::ostringstream oss;
    for (unsigned int i = 0; i < len; ++i) {
        oss << std::hex << std::setfill('0') << std::setw(2) << static_cast<int>(result[i]);
    }
    return oss.str();
}

std::string AuthToken::issue(const std::string& subject,
                             const Bytes& secret,
                             size_t lifetime_sec) {
    auto now = std::chrono::system_clock::now();
    auto issued = std::chrono::duration_cast<std::chrono::seconds>(
        now.time_since_epoch()).count();
    auto expires = issued + static_cast<int64_t>(lifetime_sec);

    std::string payload = subject + "|" + std::to_string(issued) + "|" + std::to_string(expires);
    std::string signature = hmacSHA256(payload, secret);

    return payload + "." + signature;
}

bool AuthToken::validate(const std::string& token, const Bytes& secret) {
    auto dotPos = token.rfind('.');
    if (dotPos == std::string::npos) return false;

    std::string payload = token.substr(0, dotPos);
    std::string signature = token.substr(dotPos + 1);

    // Verify signature
    std::string expected = hmacSHA256(payload, secret);
    if (expected != signature) return false;

    // Check expiry
    auto data = parse(token);
    auto now = std::chrono::duration_cast<std::chrono::seconds>(
        std::chrono::system_clock::now().time_since_epoch()).count();
    return now < data.expires_at;
}

AuthToken::TokenData AuthToken::parse(const std::string& token) {
    auto dotPos = token.rfind('.');
    std::string payload = (dotPos != std::string::npos) ? token.substr(0, dotPos) : token;
    std::string sig = (dotPos != std::string::npos) ? token.substr(dotPos + 1) : "";

    TokenData data;
    data.signature_hex = sig;

    // Parse "subject|issued_at|expires_at"
    auto p1 = payload.find('|');
    auto p2 = payload.rfind('|');
    if (p1 == std::string::npos || p1 == p2) {
        throw std::runtime_error("Invalid token payload format");
    }

    data.subject = payload.substr(0, p1);
    data.issued_at = std::stoll(payload.substr(p1 + 1, p2 - p1 - 1));
    data.expires_at = std::stoll(payload.substr(p2 + 1));
    return data;
}

} // namespace alrc
