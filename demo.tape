Output docs/demo.gif

Set FontSize 15
Set Width 1300
Set Height 750
Set Padding 12
Set Theme "Catppuccin Mocha"
Set TypingSpeed 40ms

# Fresh thread so checkpointed history can't serve stale answers.
Type "AGENT_THREAD_ID=demo-a .venv/bin/python src/agent/graph.py 'how many companies are active in London?'"
Sleep 600ms
Enter

# Model takes ~30-70s — Hide trims the wait out of the recording.
Hide
Sleep 75s
Show
Sleep 4s

Type "AGENT_THREAD_ID=demo-b .venv/bin/python src/agent/graph.py 'what does section 1.15 say?'"
Sleep 600ms
Enter
Hide
Sleep 85s
Show
Sleep 5s
