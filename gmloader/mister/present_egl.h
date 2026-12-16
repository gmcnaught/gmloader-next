/* GMLOADER_PRESENT=egl: frames go to the screen with eglSwapBuffers. For a GL
 * driver that owns the FPGA's memory (Mesa's mfgpu2, on the core Pinedra GPU ES2).
 * The video, audio and joystick windows of the gmloader cores lie at fixed
 * addresses in that memory, so nothing may map them then. */
#ifndef PRESENT_EGL_H
#define PRESENT_EGL_H
#include <stdlib.h>
#include <string.h>
static inline int Present_EGL(void)
{
    static int on = -1;
    if (on < 0) { const char *e = getenv("GMLOADER_PRESENT"); on = e && !strcmp(e, "egl"); }
    return on;
}
#endif
