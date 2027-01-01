# SPDX-License-Identifier: Apache-2.0
CC ?= cc
CXX ?= c++
COMMON := ../../common
CUDA := ../../cuda
CPPFLAGS += -I$(COMMON) -I$(CUDA)
ifeq ($(shell uname -s),Darwin)
GMP_PREFIX ?= $(shell brew --prefix gmp)
CPPFLAGS += -I$(GMP_PREFIX)/include
LDFLAGS += -L$(GMP_PREFIX)/lib
endif
CFLAGS ?= -O3 -march=native -Wall -Wextra
CXXFLAGS ?= -O3 -march=native -Wall -Wextra
LDLIBS += -lgmp
OBJS := kt_filter_v9.o kt_wheel.o kt_verify.o ktuplet_pattern.o
vpath %.c $(COMMON) $(CUDA)

.PHONY: all test clean
all: kt_filter_v9

kt_filter_v9: $(OBJS)
	$(CXX) $(CXXFLAGS) $(LDFLAGS) $^ $(LDLIBS) -o $@

%.o: %.c
	$(CC) $(CPPFLAGS) $(CFLAGS) -MMD -MP -c $< -o $@

kt_filter_v9.o: kt_filter_v9.cpp
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) -std=c++17 -MMD -MP -c $< -o $@

test_v7r: test_v7r.cpp kt_v7r_math.h kt_v7r_host.h
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) -std=c++17 -Wno-unused-function $(LDFLAGS) $< -o $@

test: kt_filter_v9 test_v7r
	./test_v7r
	./kt_filter_v9 --test
	./kt_filter_v9 --validate-known ../../../tools/records_manifest.tsv
	./kt_filter_v9 --validate-known largest_extra.tsv

clean:
	rm -f $(OBJS) $(OBJS:.o=.d) kt_filter_v9 test_v7r

-include $(OBJS:.o=.d)
