"""Launch a patch candidate with Node permissions, no credentials and no network."""
import ctypes
import os
import resource
import sys

node, root, driver = os.environ["AUDIT_NODE"], os.environ["TEMVIEW_ROOT"], sys.argv[1]
sec = ctypes.CDLL("libseccomp.so.2")
sec.seccomp_init.restype = ctypes.c_void_p
ctx = ctypes.c_void_p(sec.seccomp_init(0x7fff0000))
if not ctx:
    raise RuntimeError("Cannot initialize filter")
for name in "socket connect bind listen accept accept4 ptrace process_vm_readv process_vm_writev kill".split():
    nr = sec.seccomp_syscall_resolve_name(name.encode())
    if nr >= 0 and sec.seccomp_rule_add(ctx, 0x00050001, nr, 0):
        raise RuntimeError("Cannot install filter")
resource.setrlimit(resource.RLIMIT_CORE, (0,0))
resource.setrlimit(resource.RLIMIT_CPU, (240,245))
if sec.seccomp_load(ctx):
    raise RuntimeError("Cannot isolate candidate")
os.execve(node, [node, "--permission", "--allow-fs-read="+root, "--allow-fs-read="+driver,
                 "--max-old-space-size=1024", driver], {"TEMVIEW_ROOT":root,"LC_ALL":"C.UTF-8"})
