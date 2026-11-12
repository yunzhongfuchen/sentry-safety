# 编译鲲云 N460H 的 C 桥接库（libsentr_rb.so）
#
# 目标机没有 cmake，直接用 Makefile。
#   make                 # 编到当前目录
#   make RB_SDK=/opt/rb/rbstreamer-host-1.0.0
#   make check           # 确认导出符号

RB_SDK   ?= /opt/rb/rbstreamer-host-1.0.0
CXX      ?= g++
CXXFLAGS ?= -O2 -fPIC -std=c++17 -Wall -Wextra
INCLUDES  = -I$(RB_SDK)/include
# --disable-new-dtags：用 DT_RPATH 而非 DT_RUNPATH，让 rpath 对间接依赖也生效，
# 这样 libpipeline_host.so 的兄弟库（libffstream / librbrt_*）无需 LD_LIBRARY_PATH 也能找到
LIBS      = -L$(RB_SDK)/lib -Wl,--disable-new-dtags -Wl,-rpath,$(RB_SDK)/lib -l:libpipeline_host.so
TARGET    = libsentr_rb.so

SRCS = rb_shim.cc

all: $(TARGET)

$(TARGET): $(SRCS) sentr_rb.h
	$(CXX) $(CXXFLAGS) $(INCLUDES) -shared -o $@ $(SRCS) $(LIBS)

check: $(TARGET)
	@echo "--- exported symbols ---"
	@nm -D --defined-only $(TARGET) | grep -E ' T sentr_rb_' || echo "no symbol found"

clean:
	rm -f $(TARGET)

.PHONY: all check clean
