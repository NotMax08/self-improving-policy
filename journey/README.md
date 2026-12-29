# Teaching two robot arms to open an AirPods case

My notes on fine-tuning a robot policy at home: what I tried, what I thought was going on, and what turned out to be true.

**The goal:** two SO-101 arms pick up an AirPods case, open it, take out an AirPod, put it on the table, then close the case and put it down.

**The bigger goal:** recreate the core idea of [π\*0.6](https://www.pi.website/blog/pistar06) on cheap hardware, a robot that improves from its own attempts and from human corrections.

**Where it stands:** the newest model picks up the case in about half of its attempts, and sometimes corrects its own mistakes (step 10). It hasn't opened the lid yet.

![The gripper misses, turns to match the case and grabs it](images/12_corrects_itself.gif)

## The setup

![Three camera views](images/01_what_the_robot_sees.png)

I move two leader arms by hand and two follower arms copy them, 30 times a second. Three cameras record everything. The policy is π0.5, a vision-language-action model: it looks at the camera images, the joint angles and a short instruction, then predicts the next 50 steps of motion (about 1.7 seconds).

## 1. One big instruction wasn't enough

**What I did:** recorded 63 full demos and trained with one sentence for the whole task.

**What I saw:** it struggled to finish even the first step, picking up the case.

**What I thought:** the task has clearly different phases, so the model should be told which one it's in.

![Four stages](images/02_four_stages.png)

**What I changed:** I labelled every frame with one of four short instructions and retrained. On the robot it was clearly better, but it kept grabbing at empty air.

## 2. Is it even looking at the right thing?

I wanted to know whether the model had learned to find the case, so I built a viewer that draws its attention over the camera images.

**What I saw:** it stared at the top-left corner, all the time, even with the AirPods right in front of the wrist camera.

**What I thought:** I assumed the last layer would show the "final decision".

**What was really going on:** the last layer mostly looks at the model's own action tokens. The bright corner was a quirk that shows up in every camera, whatever is in view. The middle layers are where it reads the images.

![Wrong and right attention maps](images/04_attention_wrong_vs_right.png)

With that fixed, the maps make sense. In the last stage below, the policy picks out one tiny AirPod on the table, from two cameras.

![Attention in each stage](images/05_attention_by_stage.png)

**What I learned:** check the tool before you trust what it says about the model. And attention tells you where the model looks, not whether it will aim well. That distinction matters in step 7.

## 3. The hand that grabs was working in the dark

**What I saw:** the right wrist camera, the one on the hand that makes the first grab, was almost black for most of the reach.

![Dark wrist camera](images/03_dark_wrist_camera.png)

**What I changed:** I raised the camera's exposure as far as it goes at 30 fps, brightened the old videos to match, recorded 52 new episodes (nearly all just the pickup), and retrained.

**What I learned:** look at the data the way the model sees it. The top camera can't rescue a bad wrist camera: once the image is shrunk for the model, the case is only about 14 pixels wide.

## 4. Should I just train longer?

![Training curves](images/06_training_curves.png)

**What I thought:** maybe it needed more training, or even some overfitting.

**What the curves say:** the loss on held-out episodes levels off after about 2,000 steps, while the loss on the training demos keeps falling. After that, it's mostly memorizing.

**What I learned:** more steps weren't the answer. Better data was.

## 5. Is it the robot?

I replayed a recorded demo on the arms, and it worked. That ruled out the motors and calibration as the main problem: the arms can repeat a good grasp, so the misses come from the policy.

## 6. Teaching it to recover (DAgger)

**What I noticed:** my demos were too clean. I lined up nicely nearly every time, so the policy had rarely seen what to do when it arrives slightly off.

**What I did:** I let the policy drive, took over with the leader arms when it went wrong, and recorded only the fix. That's DAgger. I added 20 corrections and retrained.

![One DAgger correction](images/07_dagger_correction.png)

**An honest gap:** I haven't measured success rates before and after yet, so I can't say how much it helped.

## 7. Why does it grab near the middle?

**What I saw:** when it misses, it usually grabs too close to the centre, even while the attention map sits right on the case.

**What I asked:** is that overfitting, or is my data too concentrated? So I plotted where the case started in every episode.

![Every demo's case in one photo](images/09_every_demo_in_one_photo.png)

That's every starting position from my 115 demos in one photo. Here are all 135 episodes, corrections included:

![Map of case positions](images/08_case_positions.png)

The middle 80% of the demos sit in a patch about 3.5 case widths wide and only 1.3 deep. When reaching for the middle is nearly always right, the model can do well without aiming carefully. The held-out episodes come from the same patch, so the loss curves couldn't warn me.

**What I learned:** 115 demos sounds like a lot, but not if they're all nearly the same demo.

## 8. Moving the case around on purpose

**What I did:** I recorded 43 new demos with the case where the old ones weren't: nearer, farther, further left and right, and turned to more angles. I also added 6 more DAgger corrections.

![Case positions before and in this round](images/11_new_positions.png)

The old demos fill a small patch in the middle. The new ones form a ring around it. Their middle 80% covers about 6.5 × 3.3 case widths, compared with 3.5 × 1.3 before.

**What I found while labelling:** I checked where each new full demo moves from one stage to the next. In two of them, the lid fell shut while I was reaching for the AirPod, and I had to open it again. I labelled that part "open the case" a second time, so the model sees that going back a step is allowed.

I also cut the waiting at the end of the new recordings. Otherwise the model learns that standing still is part of the job.

**What I expect:** if concentrated data was the cause, misses should lean towards the centre less than before. If they don't, I was wrong about step 7. Step 10 has the first test on the arms.

## 9. Moving without stopping to think

The policy used to stop for about a quarter of a second at every plan, then jump to the new one. Real-time chunking plans in the background and blends each plan into the next.

![Real-time chunking](images/10_real_time_chunking.png)

This is a replay on recorded video. On the real arms it works too: with a new plan every 10 steps, they moved without pausing. With a new plan only every 50 steps, they still stood still about 13% of the time.

## 10. Finally counting

**What I did:** I ran the newest model on the real arms and recorded every attempt: all three cameras, the joints and every plan. I put the case somewhere else each time and restarted when it got stuck.

| Step | Worked |
|---|---|
| Pick up the case | 9 of 18 |
| Hand it to the other gripper | 5 of 7 |
| Open the lid | 0 of 5 |

These are the attempts with a new plan every 10 steps. Before that I tried every 50 steps, and it picked up the case in 1 of 5. Two hand-overs are missing from the count because I stopped those attempts right after the pickup.

**My favourite attempt** is the clip at the top of this page. The gripper comes in at the wrong angle and knocks the case. It backs off, turns about 40 degrees until the case sits square between its fingers, and then grabs it. So it was reacting to where the case ended up, not replaying a fixed motion. It did drop the case at the hand-over a few seconds later.

**Is the pull towards the middle gone?** No.

![Map of pickups and misses](images/13_robot_session_map.png)

The map includes the 5 attempts with slower planning, and only the demos where I could measure the case position (65 of the last 95).

Close to the middle it picked up the case 6 out of 8 times, and further to the sides 4 out of 15. In the clearest miss, the case was well to the left and visible to the wrist camera, but the gripper closed in the middle, 6 cm away.

The map also shows something I didn't expect: many misses are in places where I do have demos. So where the demos are can't be the whole explanation.

**What else I saw:** the policy often moves on when a step has failed. It lifts an empty gripper, or lets go of the case before the other gripper has it.

All 24 recordings, misses included, are [on Hugging Face](https://huggingface.co/datasets/notmaxxx/airpods_robot_attempts_20261228).

**How far to trust this:** it's one session, I chose the positions by hand, and I haven't run the older models the same way. So I can't say yet that the new data helped.

## 11. Would picking the best of many plans help?

**The idea:** the policy starts every plan from random noise, so the same camera images can give many different plans. I could sample 16, let a second model score them, and play the best one. That's called Q planning. But it only works if there's a good plan among the 16.

**What I did:** I went back to the recordings, sampled 16 plans every half second, and drew them on the video.

![Sixteen plans in a pickup and in a miss](images/14_action_chunks.gif)

The thin orange lines are the 16 plans for the right gripper, and the thick line is the one it played. White rings show where that plan closes the gripper. On the left they all go to the case. On the right they agree just as much, but on an empty spot next to it.

**What I found**, looking at the first grasp of 23 attempts:
- **When it worked (7 times):** 11 to 15 of the 16 plans went to within 1.5 cm of the case.
- **When it failed (16 times):** in 10 of them, not a single plan did, just before the gripper closed. There was nothing good to pick.
- **A bit earlier it looks better:** 1 to 3 seconds before the grasp, 9 of those 16 failures still had at least 3 plans that went to the case.

**What I learned:** Q planning could help, but only if it chooses while the arm is still on its way. By the time the gripper closes, it's too late. In the worst misses there was almost never a good plan, so those need more data, not better picking.

These numbers only look at where the gripper goes, not at its angle, and my measurements are good to about 1 cm. They also assume a perfect scorer, which I don't have.

**What I'll do:** record more corrections first. They fix the misses that picking can't, and I'll need successes and failures to train a scorer anyway.

## What's next

1. Test the old and new models at the same five marked spots, to see whether the new positions fixed the pull towards the centre.
2. Compare success rates over the same 20 trials.
3. Record more corrections where it fails most: the lid, pickups to the sides, and the hand-over.
4. Start on the π\*0.6 part: label successes and failures, and learn from the robot's own attempts. The same labels can train a scorer for Q planning.

## The runs so far

| Run | Data | Best held-out loss |
|---|---|---|
| 1. One instruction | 63 demos | 0.0385 at step 2,000 |
| 2. Four stages | the same 63 | 0.0386 at step 2,000 |
| 3. Brighter camera, more pickups | 115 episodes | 0.0372 at step 3,500 |
| 4. DAgger corrections | 135 episodes | 0.0353 at step 5,000 |
| 5. New positions and angles | 184 episodes | 0.0304 at step 5,000 |

Runs 1 and 2 were tested on the same held-out episodes. Runs 3, 4 and 5 each use a different set, so their numbers can't be compared directly with the others.
