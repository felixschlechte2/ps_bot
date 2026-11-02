// Minimal dependency-free test helpers.
#pragma once

#include <cstdio>
#include <cstdlib>

namespace ps_test {
inline int failures = 0;
}

#define CHECK(cond)                                                        \
  do {                                                                     \
    if (!(cond)) {                                                         \
      std::fprintf(stderr, "%s:%d: CHECK failed: %s\n", __FILE__, __LINE__, \
                   #cond);                                                 \
      ++ps_test::failures;                                                 \
    }                                                                      \
  } while (0)

#define CHECK_EQ(a, b)                                                       \
  do {                                                                       \
    auto va_ = (a);                                                          \
    auto vb_ = (b);                                                          \
    if (!(va_ == vb_)) {                                                     \
      std::fprintf(stderr, "%s:%d: CHECK_EQ failed: %s == %s (%lld vs %lld)\n", \
                   __FILE__, __LINE__, #a, #b, static_cast<long long>(va_),  \
                   static_cast<long long>(vb_));                             \
      ++ps_test::failures;                                                   \
    }                                                                        \
  } while (0)

#define TEST_MAIN_RESULT() (ps_test::failures == 0 ? EXIT_SUCCESS : EXIT_FAILURE)
