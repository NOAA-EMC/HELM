#include <amio/amio.h>
#include <unistd.h>

#include <cassert>
#include <cstdio>
#include <fstream>
#include <string>

int main() {
    char name[] = "/tmp/amio-stream-XXXXXX";
    const int fd = mkstemp(name);
    assert(fd >= 0);
    assert(close(fd) == 0);
    const std::string expected = std::string(65536, 'a') + std::string("\0b", 2);
    {
        std::ofstream file(name, std::ios::binary);
        file.write(expected.data(), static_cast<std::streamsize>(expected.size()));
        assert(file.good());
    }
    struct State {
        std::string contents;
        std::size_t chunks = 0;
    } state;
    const auto receive = [](const void *bytes, std::size_t size, void *context) -> amio_status_t {
        auto &value = *static_cast<State *>(context);
        assert(size <= 65536);
        value.contents.append(static_cast<const char *>(bytes), size);
        ++value.chunks;
        return AMIO_OK;
    };
    assert(amio_stream_file(name, receive, &state) == AMIO_OK);
    assert(state.contents == expected && state.chunks == 2);
    const auto reject = [](const void *, std::size_t, void *) -> amio_status_t { return AMIO_ERR_INVALID_POLICY; };
    assert(amio_stream_file(name, reject, nullptr) == AMIO_ERR_INVALID_POLICY);
    assert(amio_stream_file(nullptr, receive, &state) == AMIO_ERR_INVALID_INPUT);
    assert(amio_stream_file(name, nullptr, &state) == AMIO_ERR_INVALID_INPUT);
    assert(std::remove(name) == 0);
    assert(amio_stream_file(name, receive, &state) == AMIO_ERR_BACKEND_FAILURE);
}
