#ifndef MODALIB_PARTITION_SPOOL_H
#define MODALIB_PARTITION_SPOOL_H

#include "htslib/kstring.h"

#include <algorithm>
#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>
#include <unistd.h>

class PartitionSpool {
public:
    static constexpr size_t RAM_LIMIT_BYTES = 1024 * 1024;  // 1 MiB per stream per worker

    explicit PartitionSpool(const std::string& output_prefix,
                            FILE* single_thread_output = nullptr)
        : output_prefix_(output_prefix), direct_output_(single_thread_output) {}

    PartitionSpool(const PartitionSpool&) = delete;
    PartitionSpool& operator=(const PartitionSpool&) = delete;

    ~PartitionSpool() {
        if (scratch_) std::fclose(scratch_);
        std::free(buffer_.s);
    }

    void append(const char* data, size_t length) {
        if (!length) return;
        // With one worker there is no partition reordering to protect against.
        // Avoid both temporary files and growing in-memory output buffers.
        if (direct_output_) {
            if (std::fwrite(data, 1, length, direct_output_) != length)
                fail("writing single-thread output");
            return;
        }
        // Keep the same byte-append operation as the original kstring writer.
        if (kputsn(data, length, &buffer_) < 0) fail("kputsn allocation");
        if (buffer_.l >= RAM_LIMIT_BYTES) {
            open_if_needed();
            if (std::fwrite(buffer_.s, 1, buffer_.l, scratch_) != buffer_.l)
                fail("writing partition spill");
            spilled_bytes_ += static_cast<uint64_t>(buffer_.l);
            buffer_.l = 0;
        }
    }

    // Called under outputMutex, in increasing partition number. This emits the
    // original append sequence exactly: all spill chunks, then the tail buffer.
    void drain_to(FILE* output) {
        // Direct output has already been written in append().
        if (direct_output_) {
            if (output != direct_output_) fail("single-thread output mismatch");
            return;
        }
        if (spilled_bytes_ != 0) {
            if (std::fflush(scratch_) != 0 || std::fseek(scratch_, 0, SEEK_SET) != 0)
                fail("rewinding partition spill");

            char copy_buffer[64 * 1024];
            uint64_t remaining = spilled_bytes_;
            while (remaining) {
                const size_t wanted = static_cast<size_t>(
                    std::min<uint64_t>(remaining, sizeof(copy_buffer)));
                const size_t nr = std::fread(copy_buffer, 1, wanted, scratch_);
                if (nr != wanted) fail("reading partition spill");
                if (std::fwrite(copy_buffer, 1, nr, output) != nr)
                    fail("writing output from partition spill");
                remaining -= nr;
            }
            // Reuse one temporary file per worker/stream instead of creating
            // a new file for every high-coverage partition.
            if (std::fseek(scratch_, 0, SEEK_SET) != 0 ||
                ::ftruncate(::fileno(scratch_), 0) != 0)
                fail("resetting partition spill");
            spilled_bytes_ = 0;
        }
        if (buffer_.l != 0) {
            if (std::fwrite(buffer_.s, 1, buffer_.l, output) != buffer_.l)
                fail("writing output tail");
            buffer_.l = 0;
        }
    }

private:
    static void fail(const char* operation) {
        std::fprintf(stderr, "BAMConvertor: %s failed: %s\n",
                     operation, std::strerror(errno));
        std::fflush(stderr);
        std::abort(); // Never silently produce an incomplete binary output.
    }

    void open_if_needed() {
        if (scratch_) return;
        // Parent directory exists because fopen(-o) already succeeded.
        // When -o is omitted, create spools in the working directory.
        std::string pattern = output_prefix_ + ".part.XXXXXX";
        std::vector<char> mutable_name(pattern.begin(), pattern.end());
        mutable_name.push_back('\0');
        int fd = ::mkstemp(mutable_name.data());
        if (fd < 0) fail("creating partition spill");
        ::unlink(mutable_name.data()); // Cleanup even after SIGKILL.
        scratch_ = ::fdopen(fd, "w+b");
        if (!scratch_) {
            ::close(fd);
            fail("opening partition spill");
        }
    }

    std::string output_prefix_;
    FILE* direct_output_ = nullptr;
    kstring_t buffer_{};
    FILE* scratch_ = nullptr;
    uint64_t spilled_bytes_ = 0;
};

#endif // MODALIB_PARTITION_SPOOL_H
