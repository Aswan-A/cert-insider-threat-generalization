"""Run project modules using Python's Windows metadata fallbacks.

Python 3.12's optional WMI architecture query intermittently terminates this
host with STATUS_THREADPOOL_HANDLE_EXCEPTION. Bypass only that metadata query;
platform retains its standard environment/Win32 fallbacks. Model code is intact.
"""
import os
import platform
import runpy
import sys

def fallback_metadata():
    if os.name == 'nt' and hasattr(platform, '_wmi_query'):
        def unavailable(*args):
            raise OSError('Use standard platform fallback instead of optional WMI query')
        platform._wmi_query = unavailable

def main():
    fallback_metadata()
    arguments = sys.argv[1:]
    if arguments and arguments[0] == '-m': arguments = arguments[1:]
    if not arguments: raise SystemExit('Usage: python -m src.bootstrap -m MODULE [arguments]')
    module = arguments[0]; sys.argv = arguments
    runpy.run_module(module, run_name='__main__', alter_sys=True)

if __name__ == '__main__': main()
