Prompt 1:
    Give me a fix for this code which will show me an AI running that is just using random actions
    Keep the code as close to the original DQN paper as possible and the current version of the code
    Give me a link to the original paper also 

The issue with the three-year-old code seemed to be that I had to change render mode to human
I also asked that it give me a link to the original paper 

Prompt 2:
    I gave it the stacktrace from after episode 2 with the file for breakout
    The AI said the issue was with the framestackobservationa as we were now handling that
    The second minor bug was not using the device parameter

These issues were fixed and this is now included in the commit

Prompt 3:
    I gave deepseek the stacktrace and the files after episode 3 
The two issues it found was one that reset wasn't processing the frames and that seemingly there was an issue with x in model not being a tensor and the final one was that the value I was trying to print was actually two values

Prompt 4:
    I gave glm, z AI the stacktrace and the files after episode 6 halfway through
The two issues it found were with how the state was used and with the num of actions having a bug that I don't fully understand but there are now a number of checks to make sure it is a sane number so from 1-4

Prompt 5:
    I asked glm, z AI to update the agent code to include the time elapsed in the epochs
It did this without an error

Prompt 6:
    I asked deepseek by handing it the method what I was doing wrong for the test method
It then gave me code which would run and the test.py lets you look at the model and how it actually runs

Prompt 7:
    I asked z AI in a number of prompts to make the project faster as this was a copy of code from 3 years ago
The biggest issue with this is that it worked but the agent went a bit to far with the prompt, so I have now made a new branch. I didn't go through the changes with a fine tooth comb but I got the code working and the speed-up was about 2 mins which is substantial, and we can use the results from both versions of the model.
The TLDR is that AI sped up the 10 epoch length from 6 mins to 4 mins but how I don't understand

Prompt 8:
    I asked Deep seek to update the code for space invaders
This update was quite easy as I have been trying to make the code modular