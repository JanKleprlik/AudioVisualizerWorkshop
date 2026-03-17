SETUP:
 - color scheme
 - Code Window
 - Side Windows
    - Project View
    - git View
- View -> Appearance -> Presentation Assistant
- View -> Appearance -> Zen Mode
- View -> Appearance -> Distraction Free Mode
- Project View -> Burger Menu -> Behaviour -> Enable Preview Tabs
- Project View -> Burger Menu -> Behaviour -> Always Select Opened File
- use "CamelCase" Words
- honor “CamelCase” 
Refactoring
- move VisualizerConfig to separate file
  - F6
  - import automatically added 
- move make_window & next_pow2 to Utils.py
  - create class Utils.py
  - move two static utils functions there manually

- commit 
  - commit these two steps separately (use line selector)
  - forget to select matplotlib -> use Amend

- disable unused parameters on _audio_callback
- move parse_args to Utils.py
  - F6
  - rename (delete _)
  - commit
- refactor _prepare_fft_params for moving to Utils.py
  - inline cfg
  - extract into parameter
  - replace with type
    - navigate to definition
  - make static -> same as previously extracted methods
  - make a function instead of method
  - move

- see only one use for Utils methods
  - make them functions
  - add _ prefix

- extract into method get_samplerate
  - cmd + option + M
- inline device parameter

Debugging
- switch to feature/wave-mode
- run
    - nothing works
    - doesnt stop
- use pause execution functionality
    - remove while True

- Still nothing works
    - examine git history
    - revert suspicious commit

- Run, now there is line up
    - put print breakpoints to rebuild_view
    - won't work -> wait until one iteration is finished -> setup disabled until other is hit
       - to figure out which mode is broken
  
- put a conditional break mode[0] == "wave" point to update
    - at for c in chunks do Evaluate Expression
       - len(  list(filter(lambda x: x > 0.9, buf))  )
→ all seems fine -> no high values
    - break point at build_wave
      - investigate wave_buf values -> Data View 
      - renderers 
        - nd array vs list
        - show graph
VCS
- Cherrypick fix from `fix/wave_buf_y_axis`
- Rebase onto `refactoring`
  - solve easy ones automatically
  - accept both L -> R
  - create two commits
  - interactive rebase
    - do fixups
