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
    "I want to take the code currently in the repo for breakout and both move it into the main jupyter notebook and also adapt it to space invaders. If there are any issues which would make the notebook unable to run or improvements you would suggest then apply those also. Any code changes should be commented in an informative manner. My goal is to obtain results for our final report."
    This produced a notebook which I made a new branch for, that had many changes and additions which needed to be reviewed.
    We then discussed using this as a comparison to the other two notebook implementations to see which one would perform the best.

Prompt 8:
    I asked claude to prepare a new notebook that takes the code from main with minimal changes to run it alongside williams branch and kaidens branch to compare the three notebooks. I also asked it to write a comparison notebook and a double dqn version of williams branch.
    The generated notebooks were ran overnight in order to generate results and compare their implementations to learn what would be most effective for us to move forward with. 

Prompt 9:
    I asked claude to fix the epsilon exploration rate in the original and Kaiden notebooks from falling too slowly.
    This was then used to run both of these notebooks overnight with their step counts increased to 1.25 million, alongside the main notebook again with a different seed for comparison.
