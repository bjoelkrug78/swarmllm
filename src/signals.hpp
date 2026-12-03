// Stop signals, handled by ONE thread. A signal handler runs in whichever thread the kernel picks, and a thread that is blocked in recv() on a socket with a receive timeout does not
// get its call restarted (signal(7): such calls always fail with EINTR): it drops its connection, so a request to stop a node or a trainer cleanly breaks a request somewhere else - for
// instance the last step of a training run, in the middle of its commit. So SIGINT and SIGTERM are BLOCKED in every thread of the process and a dedicated thread takes them with sigwait():
// the first one runs `first` (in a thread of its own, so that waiting for something does not stop the second signal from being seen); a second one ends the process at once.
// block_stop_signals() must run before the process starts any other thread (the signal mask is inherited), which is why commands call it first thing.
#pragma once
#ifdef _WIN32
// Windows has no SIGTERM and no signal masks: a console program is told to stop by a control event (Ctrl+C, Ctrl+Break - which a parent sends to a child it has started in a group of its own - closing the
// window, shutting down). The first one runs `first` in a thread of its own; a second one ends the process at once.
#include <windows.h>
#include <atomic>
#include <functional>
#include <thread>
namespace swarm::sig {
inline void block_stop_signals() {}
inline void unblock_all() {}
inline void on_stop(std::function<void()> first) {
  static std::function<void()> f; static std::atomic<int> n{0}; f = std::move(first);
  SetConsoleCtrlHandler([](DWORD t) -> BOOL { if (t != CTRL_C_EVENT && t != CTRL_BREAK_EVENT && t != CTRL_CLOSE_EVENT && t != CTRL_SHUTDOWN_EVENT) return FALSE; if (++n == 1) std::thread(f).detach(); else _exit(130); return TRUE; }, TRUE);
}
}  // namespace swarm::sig
#else
#include <pthread.h>
#include <signal.h>
#include <unistd.h>
#include <functional>
#include <mutex>
#include <thread>

namespace swarm::sig {

inline void block_stop_signals() { sigset_t ss; sigemptyset(&ss); sigaddset(&ss, SIGINT); sigaddset(&ss, SIGTERM); pthread_sigmask(SIG_BLOCK, &ss, nullptr); }
inline void unblock_all() { sigset_t none; sigemptyset(&none); pthread_sigmask(SIG_SETMASK, &none, nullptr); }   // (in a child, before exec: a process that is started must not inherit a blocked SIGTERM)

inline void on_stop(std::function<void()> first) {
  static std::once_flag once;
  std::call_once(once, [first] {
    sigset_t ss; sigemptyset(&ss); sigaddset(&ss, SIGINT); sigaddset(&ss, SIGTERM); pthread_sigmask(SIG_BLOCK, &ss, nullptr);
    std::thread([ss, first] { int n = 0; for (;;) { int sg = 0; if (sigwait(&ss, &sg) != 0) continue; if (++n == 1) std::thread(first).detach(); else _exit(130); } }).detach();
  });
}

}  // namespace swarm::sig
#endif
