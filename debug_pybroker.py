from pybroker import Indicator
import inspect

print("Inspecting pybroker.Indicator.__init__ signature:")
try:
    print(inspect.signature(Indicator.__init__))
except Exception as e:
    print(e)

print("\nAttempting instantiation:")
try:
    # Try the way I did
    ind = Indicator('test', lambda x: x, {})
    print("Success: Indicator('test', lambda x: x, {})")
    print(f"Name: {ind.name}")
except Exception as e:
    print(f"Failed: {e}")

    print("Success: Indicator('test2', lambda x: x)")
except Exception as e:
    print(f"Failed standard: {e}")

from pybroker import Strategy
print("\nInspecting Strategy methods:")
print(dir(Strategy))
