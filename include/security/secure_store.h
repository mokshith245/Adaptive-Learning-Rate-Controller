#pragma once

#include "security/aes_crypto.h"
#include "security/auth_token.h"
#include <string>
#include <vector>

namespace alrc {

class SecureStore {
public:
    using Bytes = std::vector<uint8_t>;

    SecureStore(const Bytes& encryptionKey, const Bytes& authSecret);

    // Save data to file (encrypted), requires valid auth token
    void save(const std::string& filepath,
              const Bytes& data,
              const std::string& token);

    // Load data from file (decrypted), requires valid auth token
    Bytes load(const std::string& filepath,
               const std::string& token);

    // Issue a token for store access
    std::string issueToken(const std::string& subject, size_t lifetime_sec = 3600);

private:
    Bytes encryptionKey_;
    Bytes authSecret_;
};

} // namespace alrc
