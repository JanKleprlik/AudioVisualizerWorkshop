# Demo01: AudioVisualizer runner
# - code completion
#   - full line -> local model
#   - multiline completion -> Mellum
# - cmd + /
# - AI assistant
#   - chat
#   - agents
#   - MCP servers -> just google them
#   - Apply
#   - errors
#   - @aware
#   - have problem -> select -> apply!
# - generate tests
# - 
# -> film this shit


def foo():
    pass

def foo2():
    pass

# Demo01: AudioVisualizer runner
# Convenience script for launching the real-time microphone FFT visualizer.

from AudioVisualizer import main as visualizer_main


if __name__ == "__main__":
    # Forward any CLI args to the visualizer
    import sys
    try:
        visualizer_main(sys.argv[1:])
    except KeyboardInterrupt:
        pass
