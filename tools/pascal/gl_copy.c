// SPDX-License-Identifier: GPL-2.0-only
// Off-screen, unchanged OpenGL workload for the before/during/after comparison.
#define GL_GLEXT_PROTOTYPES
#include <EGL/egl.h>
#include <EGL/eglext.h>
#include <GL/glcorearb.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static EGLDisplay display;
static EGLContext context;
static GLuint buffers[2], program, query;
static unsigned size;

#define CHECK(x)                                                                                   \
    do {                                                                                           \
        if (!(x)) {                                                                                \
            fprintf(stderr, "GL check failed: %s\n", #x);                                          \
            return 0;                                                                              \
        }                                                                                          \
    } while (0)

const char *gl_setup(unsigned bytes, const void *input) {
    const char *shader = "#version 430\n"
                         "layout(local_size_x=256) in;\n"
                         "layout(std430,binding=0) readonly buffer A { uvec4 src[]; };\n"
                         "layout(std430,binding=1) writeonly buffer B { uvec4 dst[]; };\n"
                         "void main(){uint i=gl_GlobalInvocationID.x; dst[i]=src[i];}\n";
    PFNEGLQUERYDEVICESEXTPROC devices =
        (PFNEGLQUERYDEVICESEXTPROC)eglGetProcAddress("eglQueryDevicesEXT");
    PFNEGLQUERYDEVICESTRINGEXTPROC describe =
        (PFNEGLQUERYDEVICESTRINGEXTPROC)eglGetProcAddress("eglQueryDeviceStringEXT");
    CHECK(devices && describe);
    EGLDeviceEXT list[16];
    EGLint n;
    CHECK(devices(16, list, &n));
    for (int i = 0; i < n; i++) {
        const char *extensions = describe(list[i], EGL_EXTENSIONS);
        if (extensions && strstr(extensions, "EGL_NV_device_cuda")) {
            display = eglGetPlatformDisplay(EGL_PLATFORM_DEVICE_EXT, list[i], NULL);
            break;
        }
    }
    CHECK(display != EGL_NO_DISPLAY);
    CHECK(eglInitialize(display, NULL, NULL));
    CHECK(eglBindAPI(EGL_OPENGL_API));
    const EGLint attr[] = {EGL_SURFACE_TYPE, EGL_PBUFFER_BIT, EGL_RENDERABLE_TYPE, EGL_OPENGL_BIT,
                           EGL_NONE};
    EGLConfig cfg;
    EGLint count;
    CHECK(eglChooseConfig(display, attr, &cfg, 1, &count) && count == 1);
    const EGLint version[] = {EGL_CONTEXT_MAJOR_VERSION, 4, EGL_CONTEXT_MINOR_VERSION, 3, EGL_NONE};
    context = eglCreateContext(display, cfg, EGL_NO_CONTEXT, version);
    CHECK(context != EGL_NO_CONTEXT);
    CHECK(eglMakeCurrent(display, EGL_NO_SURFACE, EGL_NO_SURFACE, context));
    CHECK(strstr((const char *)glGetString(GL_VENDOR), "NVIDIA"));
    GLuint cs = glCreateShader(GL_COMPUTE_SHADER);
    glShaderSource(cs, 1, &shader, NULL);
    glCompileShader(cs);
    GLint ok;
    glGetShaderiv(cs, GL_COMPILE_STATUS, &ok);
    CHECK(ok);
    program = glCreateProgram();
    glAttachShader(program, cs);
    glLinkProgram(program);
    glDeleteShader(cs);
    glGetProgramiv(program, GL_LINK_STATUS, &ok);
    CHECK(ok);
    glUseProgram(program);
    size = bytes;
    CHECK(bytes && !(bytes % 4096));
    glGenBuffers(2, buffers);
    for (unsigned i = 0; i < 2; i++) {
        glBindBufferBase(GL_SHADER_STORAGE_BUFFER, i, buffers[i]);
        glBufferData(GL_SHADER_STORAGE_BUFFER, size, i ? NULL : input, GL_STATIC_COPY);
    }
    glGenQueries(1, &query);
    CHECK(glGetError() == GL_NO_ERROR);
    return (const char *)glGetString(GL_RENDERER);
}

// Clear the destination outside the timed interval so stale results cannot pass.
int gl_clear_output(void) {
    glBindBuffer(GL_SHADER_STORAGE_BUFFER, buffers[1]);
    glClearBufferData(GL_SHADER_STORAGE_BUFFER, GL_R32UI, GL_RED_INTEGER, GL_UNSIGNED_INT, NULL);
    glFinish();
    return glGetError() == GL_NO_ERROR;
}

double gl_batch(int repeats) {
    GLuint64 ns;
    glBeginQuery(GL_TIME_ELAPSED, query);
    for (int i = 0; i < repeats; i++) {
        glDispatchCompute(size / 4096, 1, 1);
        glMemoryBarrier(GL_SHADER_STORAGE_BARRIER_BIT);
    }
    glEndQuery(GL_TIME_ELAPSED);
    glGetQueryObjectui64v(query, GL_QUERY_RESULT, &ns);
    CHECK(glGetError() == GL_NO_ERROR);
    return ns * 1e-6;
}

int gl_check(const void *input) {
    glMemoryBarrier(GL_BUFFER_UPDATE_BARRIER_BIT);
    glBindBuffer(GL_SHADER_STORAGE_BUFFER, buffers[1]);
    void *p = glMapBufferRange(GL_SHADER_STORAGE_BUFFER, 0, size, GL_MAP_READ_BIT);
    CHECK(p);
    int equal = !memcmp(p, input, size);
    CHECK(glUnmapBuffer(GL_SHADER_STORAGE_BUFFER));
    return equal && glGetError() == GL_NO_ERROR;
}

void gl_close(void) {
    glDeleteQueries(1, &query);
    glDeleteBuffers(2, buffers);
    glDeleteProgram(program);
    eglMakeCurrent(display, EGL_NO_SURFACE, EGL_NO_SURFACE, EGL_NO_CONTEXT);
    eglDestroyContext(display, context);
    eglTerminate(display);
}
