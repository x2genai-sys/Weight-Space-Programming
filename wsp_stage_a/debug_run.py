import faulthandler
import runpy
import sys

# Print every Python thread's stack every 30 seconds
faulthandler.dump_traceback_later(
    30,
    repeat=True,
    file=sys.stderr
)

# Execute the original module with its arguments
sys.argv = ["wsp.run_a2"] + sys.argv[1:]
runpy.run_module("wsp.run_a2", run_name="__main__")
