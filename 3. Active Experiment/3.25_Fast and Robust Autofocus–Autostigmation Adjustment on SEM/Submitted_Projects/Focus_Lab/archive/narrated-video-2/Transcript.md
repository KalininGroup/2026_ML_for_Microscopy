# Travel Limits · spoken transcript

Rohitdutt Pujari · FAU Erlangen · 3.25. AI voice by ElevenLabs, George, Eleven v4. No music. Images by Zhang et al., SEM-FASTGym V1.0, CC BY 4.0.

**00:00**  
Here are two ways to get a sharp image on a scanning electron microscope. One searches for a peak. The other learns which way to turn three controls. Which one would you trust tomorrow?

**00:12**  
I tested both on forty recorded regions in S E M Fast Gym. Each trial starts at one of the recorded settings. The controller sees only the images it requests, and its own moves.

**00:24**  
Look at what happens when I move the focus, then each stigmator, a step in either direction. A small neural network reads the changes in texture and predicts a correction. It can change several controls before taking another image.

**00:39**  
With twenty-five requests, the learned controller stopped exactly at the expert setting seventy-two percent of the time. The strongest matched classical method reached sixty percent. The learned method used about one more request.

**00:54**  
Now look at the edges. The simulator makes images outside the recorded grid. If every run that needs one counts as a failure, the lead shrinks to less than one percentage point.

**01:05**  
Then I held out a whole recording date at a time. The learned controller fell to fifty-eight percent. Classical search stayed near sixty. The ranking reversed.

**01:16**  
My recommendation is to test on a new session before relying on learned corrections. The replay lets you inspect a success and a miss, one image at a time.
