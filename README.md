# room-monitor

Watches a room through a network camera (RTSP) and shows, live, who is there, what they are
doing and what objects are around. It also records annotated video and keeps an event log.
Everything runs locally on the laptop's CPU; no video leaves your network.

## The live screen

```bash
deploy/open-dashboard.sh        # or open http://127.0.0.1:8088 in a browser
```

It shows the camera picture with a box around every person and object, a panel for each person
(activity, body, attention, what they touch and wear, hands, movement and face), the list of objects, a description of the
room and what is happening in it, and a running log. The page is only reachable from this computer.

### Ways of seeing

The switch under the picture (or the keys 1 to 6) changes how the picture is shown:

| View | Shows |
|---|---|
| Real | what the camera sees |
| 3D | the picture pushed into depth; drag to look around, scroll to zoom, double-click to reset |
| Robot | the room as points coloured by distance, from amber (near) to blue (far), like a laser scanner |
| X-ray | a negative with glowing outlines, and the body's joints and bones drawn over people |
| Black and white | the picture without colour |
| Maths | the measurements: outlines, areas, angles, distances, speeds and corners |

"Clearer" (key C) works in every view. Parts that stand still are averaged over several pictures, which
removes noise; compression blocks are smoothed, edges are sharpened and shadows are brightened. This happens on the
graphics chip and changes only what is shown. It brings out what the camera caught, but it can't add
detail that isn't there: a small camera stream stays the limit.

In the maths view every thing has its outline and these numbers:

| Number | Meaning |
|---|---|
| P | how much of the evidence is for this name |
| c | the centre of the outline, in pixels from the top left |
| A | its area, as a share of the picture |
| L | the length of its edge |
| θ | the direction of its longest axis: 0° is flat, 90° is upright |
| 4πA/L² | roundness: 1 is a circle, near 0 is thin or jagged |
| depth | 0 is the furthest and 1 the nearest thing in the picture |

On people it shows the angle in each visible joint (180° is straight), the path and speed of the
hands, and the distance to the three nearest things. The small squares are corners, the places a
machine follows to see movement. Lengths are in pixels until something has been measured (see below).

### The improved picture

The screen at the top right shows a close-up of the live picture, enlarged and cleaned. Drag the line in
it to compare: left of it is the camera's own picture, right of it the improved one. The buttons choose the size:

| Button | Pixels |
|---|---|
| 1080p | 1920 × 1080 |
| 2K | 2560 × 1440 |
| 4K | 3840 × 2160 |

"Open large" (key F) shows the whole picture in that size; scroll to zoom up to eight times, drag to move,
Escape to close. "Save picture" saves it as a JPEG file in the size that was chosen.

The camera's largest picture has 1280 × 720 pixels, so the others are worked out: noise is averaged away where
nothing moves, and lines are enlarged along their direction, so that they have no steps. Tested by halving three
real pictures and enlarging them again, the result is closer to the original (33.2 dB) than with
ordinary methods (30.6 dB bilinear, 32.7 dB Lanczos). It is easier to read, but shows nothing that the camera
didn't catch; only a camera with more pixels does that.

### Drawn over the picture

Five more buttons work together with every view:

| Button | Key | Shows |
|---|---|---|
| Arrows | A | where everything that moves is heading; longer and more amber is faster |
| Predict | P | where hands and people will be in ¼, ½ and 1 second |
| Heat map | H | where people spent their time, today or over the last 7 days (not in the 3D views) |
| Measure | M | the tool that teaches the monitor real sizes |
| Name | N | the tool to tell the monitor what a thing is |

**Predict** draws circles that should hold the hand four times out of five. A hand often turns round
within a quarter of a second, so its speed is measured over the camera's own pictures, and the monitor
compares every prediction with what happened. It uses only as much of the speed as has proved right. The line above the
buttons says how far off it is, next to how far off "the hand stays where it is" would be.

**Heat map** adds up the seconds that somebody covered each spot, per day and per kind of room, in
`output/heat/`. It is deleted with the recordings, after `RETENTION_DAYS`.

**Measure** gives sizes in centimetres. Measure something flat that faces the camera with a tape, press M,
drag a line over it from edge to edge, and type its length. Sizes then appear in the
list of objects and in the maths view, where the hands get cm/s.

- With one measurement, things about as far away as that one are right, and the others say "about". A
  second one, much nearer or further away, makes sizes better everywhere.
- Sizes are what the camera sees: something turned away from it is really longer, and something partly
  hidden is really larger.
- When the camera is moved, the sizes disappear and the tool asks to measure again. This is noticed
  while a 3D view or the maths view is open.

### Teaching it names

Some things no model gets right, such as a hat that hangs upside down on a whiteboard. Press **Name** (N),
click on the thing, or drag a box around it, and type what it is. "Name it" in the list of unsure things
does the same. "Hide it" stops the monitor from showing something that isn't there or doesn't matter.

A named thing is recognised by its edges, which stay the same when the light changes, so it needs no
model that knows it. The monitor looks at each one every two seconds or so, and says when it is gone,
back, or was moved. Somebody standing in front of it doesn't count as gone.

It is found in another place only when it still looks about the same there: not when it was turned
round, or is much nearer. When the camera itself is moved, things may have to be named again. Plain
surfaces without edges can't be recognised. The names, with a small grey picture of each thing, are kept in
`output/names.json`; "Forget" removes one.

A click on an activity photo opens it in the same place, where it can be seen in every way as well;
Escape or "Back to live" returns to the camera.

The distances are estimated from the picture by Depth Anything V2 (small), about once a second and
only while a 3D view is open. They say what is nearer, not how many metres it is. Black gaps in 3D
are places the camera can't see, behind things. X-ray is an effect and does not see through anything; the bones
are the 17 points of the pose model. Recordings are always saved as the real picture.

A person counts once they have been seen to move. Person-shaped things that never move, such as
clothes on a chair, are drawn in grey as "Unverified shape". Someone who stays completely still
for five minutes also turns grey until they move again. A shape whose face is inside a hat has to walk
before it counts, because a chair with clothes on it can be nudged.

## What it can tell

| Panel line | Values | How |
|---|---|---|
| Activity | dancing, exercising, cleaning the floor, brushing the teeth, playing the guitar, moving energetically on the spot, lifting a leg, stretching a leg out, eating (with a spoon or a fork), using the computer, reading papers, using a phone, having a drink, talking, talking with hand movements, making hand signs, gesturing, washing or tidying up at the sink, handling the dishes, busy with the pots or the stove, using the oven or microwave, busy at the fridge or whiteboard, walking around, resting, lying down, ... and for how long | the lines below, over the last 6 seconds; quiet ones, such as looking around, over 15 |
| Activity at the computer | working at the keyboard | a hand below or in front of a screen, or on a keyboard |
| Activity at a desk | busy at the desk, standing at the desk | a hand on or just above the desk, when nothing more certain is seen |
| Body | standing, sitting, leaning on the table, lying, walking (to the left, to the right), shifting position | how far the shoulders travel, their height, the chair |
| Attention | focused on the screen, looking down (at papers, at a phone), looking at something in hand, head down, resting head, looking at the camera, left, right, facing away | where the nose points compared with the ears, and what is there |
| Hands | hand at face, hand(s) on head, arm(s) raised, arms spread wide, reaching out, drinking | wrists compared with the head and shoulders |
| Hands (signs) | open palm, fist, thumbs up, thumbs down, pointing up, victory, OK, love-you, rock, two or three fingers | 21 points on each hand held at chest height or above |
| Touching | names of the things under a moving hand | the hand is over the thing for a moment |
| Touching (own body) | nose, mouth, chin, cheek, ear, eye, forehead, temple, jaw, throat, top or back of the head, back of the neck, shoulder, chest, arm, elbow, hip, leg, knee, foot, or only "head" or "face" when the exact part isn't clear | the fingertips compared with a simple head and the body's joints, in two pictures at least |
| Holding | spoon, fork, knife, phone, cup, glass, bottle | close-ups of every hand within reach, compared with descriptions; two looks have to agree |
| Wearing | headphones, watch | several looks at the head and the wrists, compared with bare ones |
| Movement | which hand moves, the shape (straight line, zigzag, circle, curve, side to side, up and down, there and back), the direction, wide or small, slowly or quickly; hands moving apart or together | the path of each wrist over the last 3 seconds |
| Face | calm, smiling, laughing, yawning, frowning, surprised, eyes closed, talking | 478 points on the face |

Activities are an interpretation of the measurements: "using the computer" means sitting and
facing the screen. Left, right, up and down are as seen in the picture; the hands are the person's
own left and right, which the body model can mix up when it sees someone from the side.

The room line gives the kind of room, the light, and what the room is equipped for, from the
objects seen in the last ten minutes. When the light goes off the camera switches to infrared and the
picture loses its colours; the room then keeps its name unless another one is at least 75% certain.

A lifted leg is one whose thigh points forward or up while somebody stands. For somebody who sits only a knee
above the hip or a shin that is stretched out counts, because sitting lifts the thighs as well.

Dancing and the other actions at the start of that row are told from two and a half seconds of film at the camera's
full speed, by a small video model that learned from examples. Three looks within ten seconds have to agree. On clips
from UCF101 it recognised dancing in 139 of 140 looks, and took something else for dancing in 4 of 352, all of them
skipping rope. Only the actions that it told apart well are used: in a small room it is often wrong about the others.

### Conclusions

What somebody does for a while is joined into one episode, even when they pause for up to ten seconds. While it goes
on, the screen shows it under "So far". When it is over, one sentence sums it up, such as "Person 1 was dancing for
2 minutes, with short breaks". When somebody leaves after more than a minute, another one sums up the visit:
"Person 1 was here for 25 minutes: mostly at the computer (20 minutes), dancing (2 minutes)". Episodes shorter than ten
seconds are left out, and at the desk or the computer those shorter than two minutes.

The camera sees no depth, so a hand in front of a thing counts as touching it, and a hand in front of the
face as touching the face. What hangs on the wall only counts for somebody who faces it. Work is judged over
the last 20 seconds, so a short pause doesn't end it. "Washing or tidying up at the sink" means
busy hands around the tap; which of the two it is can't be told apart.

People who are partly hidden are followed too. The monitor learns what the empty room looks like
(this takes a few minutes after a start) and notices when something moving hides part of it, such as an
arm reaching in or somebody right in front of the camera. This needs a camera that stays in place.
Somebody alone who comes back within two minutes keeps their number; the monitor doesn't
recognise faces, so somebody else walking in just then would get that number as well.

A photo is saved when somebody starts an activity, and every minute while it goes on. Looking up or down
is not a new activity. Nothing is saved while it isn't clear which way up the picture is. Photos show
the person's outline, the activity and what they touch. They are kept in `activity_photos/` next to
the recordings, for as long as the recordings, and the newest twelve are on the dashboard.
`--no-photos` turns this off.

Each photo is made from the last six pictures. What stood still is averaged, which removes the
camera's noise; what moved comes from the newest picture only. The result is enlarged to 1920 pixels
wide, sharpened, and brightened in the shadows. `--plain-photos` saves the camera's picture as it is.

"Room looks" says how organized the room is (organized, fairly organized, a bit untidy, messy) and
whether it is clean (clean, in need of cleaning, or not clear), checked every two minutes, with the
loose things that were left out. This is an impression from the picture, tuned on 29 photos: order is
judged fairly well, cleanliness only when it is obvious. Dust, smells and stains too small to
see are missed.

The face line describes what the face shows, not what the person feels. It needs a view of the
face: when it is turned more than about 60 degrees from the camera the panel says "turned away"
instead of guessing. "Talking" means the jaw is seen moving; no sound is recorded.

The thresholds are constants at the top of `behaviour.py`, `motion.py` and `face.py`.

### Diary

"Diary" at the top of the live screen opens a page for each day: a few sentences that sum it up, a timeline of when somebody
was in view and what they were doing, and every visit of a minute or longer. Today's page follows along. It is put together
from the event log, so it also covers days before the diary existed.

- It adds up time for the room, not for each person: the monitor numbers people, but doesn't know who they are.
- The same activity again within a minute counts as once, and a pause inside isn't added to its time.
- It is only as good as what was recognised: a hat on a chair taken for a person counts as somebody in view.
- Time in which the monitor or the camera was off is shown as such. Logs from before 2 January 2027 don't say when the
  monitor was stopped, so on those days only the camera's interruptions are shown.

## Messages on the phone

A Telegram bot can tell you what is happening while you are away: who arrives and leaves, a possible fall,
what somebody is doing, the conclusion afterwards, and when the camera stops working. Most messages come with a picture. It is free.

1. In Telegram, write `/newbot` to @BotFather. It answers with a token.
2. Run `.venv/bin/python telegram.py`. It asks for the token and shows a code to send to your new bot.
3. Run `systemctl --user restart room-monitor`.

| Write to the bot | It answers with |
|---|---|
| `/snapshot` | a picture of the room now, and what is happening |
| `/status` | the same without the picture |
| `/pause 30` | no messages for 30 minutes; an hour without a number |
| `/resume` | messages again |

An activity is told once it has lasted four seconds, at most one every 20 seconds, and the same one not again
within five minutes. The bot obeys only your chat. Telegram can read what bots send: these chats are not
encrypted from end to end.

WhatsApp has no free official way to do this. Its own interface needs a business account, a second phone number
and paid templates; programs that act as WhatsApp Web break its terms and can get your number banned.

## What it saves

- `room_<date>_<time>.mp4`: annotated H.264 video, five minutes per file. It goes to the
  `room-monitor` folder on the USB drive named by `USB_UUID`, or to `output/` when the drive is
  not plugged in. The drive is tried again at each new file.
- `output/events.jsonl`: one JSON line per change: `room`, `objects`, `arrived`, `left`,
  `condition`, `activity`, `touch`, `motion`, `gesture`, `expression`, `fall`, `camera` (the picture was turned the right
  way up, stopped, or came back) and `monitor` (started or stopped). The diary is made from it.
- `output/heat/`: one small file per day and room for the heat map. `output/ruler.json` holds what was
  measured, and `output/predictions.json` how good the predictions were.
- `output/names.json`: the things you named.
- `output/status.json`: the current state, rewritten every five seconds. `online` is false while the
  camera sends nothing.

Recordings are deleted when older than `RETENTION_DAYS`, or oldest first when they pass
`USB_MAX_GB` (or `LOCAL_MAX_GB` on the laptop) or leave less than 2 GB free. Only files named
`room_*.mp4` in those folders are ever deleted.

## Setup

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt    # ffmpeg must be installed too
cp .env.example .env                         # camera address, credentials, USB drive
.venv/bin/python export_models.py            # downloads and builds the models, once; needs uv for the video model
```

### How things get their names

The object detector always answers with the closest name it knows, so on its own it calls a beer can
a cup when "can" is missing from its list. Names are therefore only shown when enough evidence
agrees. For every thing, three numbers are multiplied for each possible name (as in Bayes' rule):

- how sure the detector was of that name, averaged over the sightings and turned into odds;
- how well the name fits close-ups of the thing, judged by CLIP, a second model;
- how likely such a thing is in this kind of room (a toilet in an office is not).

A thing that keeps the same name for forty sightings gains weight: seen from below, a screen or a desk
fits no close-up well, but the detector is right about it fifty times in a row. This doesn't apply when
the close-up clearly shows something else.

A close-up of a desk also shows the whiteboard behind it. What the comparison says about a neighbour
that is already known is therefore left out.

A name that holds less than 55% of the total is not reported. The thing is then listed under "Not
sure what these are", with the best guess, and drawn in grey. Something that stays behind a person
can't be compared; it is named only when the detector alone is at least 58% sure, or 40% once the name has proved steady. A find that is too uncertain to be
announced (15 to 30%) still counts as a sign that a known thing hasn't gone.
`--no-second-opinion` turns the comparison off.

A name that you give yourself always wins: see "Teaching it names".

To change what the system looks for, edit `vocabulary.py` and run `export_models.py` again.

## Usage

```bash
.venv/bin/python run.py                              # live camera and dashboard
.venv/bin/python run.py --no-record                  # watch only, save no video
.venv/bin/python run.py --source clip.mp4            # a recorded file, for testing
.venv/bin/python run.py --no-pose                    # objects and room only
.venv/bin/python snapshot.py 3                       # save 3 frames to check the connection
```

## Design

- `ingest.py` reads the stream in a thread, turns it upright and keeps only the newest frame, so
  slow detection never delays the picture. It reconnects when the stream drops.
- `orientation.py` works out which way up the picture is by comparing how much the detector
  recognises each way, and turns it if the camera is flipped. `CAMERA_ROTATE` can fix it instead.
- `detector.py` finds objects with YOLOE-26s, limited to the names in `vocabulary.py`.
- `naming.py` weighs the detector's name against CLIP's and the room, and may answer "not sure".
- `pose.py` finds people and 17 body keypoints with YOLO11n-pose, and tracks them with ByteTrack.
- `memory.py` turns flickering detections into a steady list, and measures movement.
- `activities.py` labels posture (standing, sitting, lying) from keypoints and detects falls.
- `behaviour.py` works out movement, attention and gestures from how the body moves over the
  last few seconds.
- `shapes.py` learns the empty room and finds people the pose model can't make out.
- `touch.py` works out what the hands touch and what work that is.
- `head.py` turns a simple 3D head until it fits the tracked nose, eyes and ears, which gives the other parts
  of the head; `bodyparts.py` tells which part a hand is on.
- `wearing.py` tells whether somebody wears headphones.
- `holding.py` finds hands anywhere within reach and tells what they hold, whether somebody eats, and whether
  there is a watch on the wrist, with SigLIP 2 and CLIP.
- `legs.py` finds lifted legs and hands on legs. A larger body model (YOLO26m-pose) looks for them beside the
  live picture, because the small one loses legs when the head is out of view.
- `moves.py` recognises dancing and other actions by their movement, with the video model X3D-S.
- `episodes.py` joins moments into episodes and draws the conclusions.
- `later.py` runs slow models beside the live picture, so that they don't hold it up.
- `motion.py` describes the path of each hand; `doing.py` names the activity.
- `scenery.py` describes the room; `condition.py` judges whether it is organized and clean.
- `face.py` reads the face with three small MediaPipe networks run by OpenVINO.
- `hands.py` reads hand signs with the MediaPipe Gesture Recognizer networks, run by OpenVINO.
- `actions.py` writes the sentences.
- `scene.py` labels the room with CLIP, helped by the objects in it; below 50% confidence the
  room is unknown.
- `pipeline.py` ties it together. When nothing moves, the models run much less
  often; a television or screen in view is learned and ignored.
- `photos.py` keeps photos of what people do; `clearer.py` makes them sharper than the camera's picture.
- `recorder.py` and `storage.py` write the video and choose where it goes.
- `restart.py` restarts a camera whose video hangs, over ONVIF.
- `dashboard.py` and `static/index.html` are the live screen; `static/views.js` draws the other ways
  of seeing on the graphics chip.
- `geometry.py` measures outlines and joints; `static/maths.js` draws the measurements.
- `depth.py` estimates how far away things are, for the 3D views.
- `flow.py` finds the movement arrows with dense optical flow, checked there and back.
- `predict.py` traces hands through the camera's pictures and learns how far to trust their speed.
- `heat.py` adds up where people spend their time.
- `ruler.py` turns pixels into centimetres: pixels per centimetre grow in a straight line with the
  depth model's numbers, and the measured things give that line.
- `diary.py` turns the event log into the days of the diary; `static/diary.html` shows them.
- `telegram.py` sends messages to the phone and answers there, in threads of its own.
- `static/hd.js` makes the improved picture.
- `static/overlays.js` draws the arrows, the predictions, the heat map and the ruler.
- `teach.py` remembers the things you named and finds them again by their edges; `static/names.js` is the
  part of the page where you name them.

## When there is no picture

The dashboard says how long the picture has been gone and what is wrong:

- "on the network but sends no video": the camera's video server hangs. Press "Restart the camera", or
  unplug the camera, wait ten seconds and plug it in again.
- "cannot be found on the network": check its power and Wi-Fi, and `CAMERA_HOST` in `.env`.

The button asks the camera's ONVIF service to restart it, which often still works when the video doesn't.
Nothing else on the camera is changed. `CAMERA_ONVIF_PORT` sets the port when it isn't 8899.

The monitor keeps trying, after 5, 10, 20, 40 and then every 60 seconds, so that a struggling camera
isn't flooded with connections. Nothing needs to be restarted once the camera works again.

## Tests

```bash
.venv/bin/python -m unittest discover tests
```

The tests cover the logic that needs no camera or model. Model-based behaviour is checked on
recorded video.

## Privacy

Credentials stay in `.env`, which is git-ignored. Output folders (`output/`, `snapshots/`) are
also ignored, because they contain footage of people. Pictures leave this computer only when you set up
Telegram. Recordings on the USB drive are not
encrypted: anyone who has the drive can watch them.

## Running as a service

The pipeline can run unattended as a systemd user service. It restarts on failure,
reconnects when the camera drops, and deletes recordings older than `RETENTION_DAYS` (default 7).

```bash
deploy/install.sh                         # installs and starts room-monitor.service
systemctl --user status room-monitor      # check it is running
journalctl --user -u room-monitor -f      # follow the logs
cat output/status.json                    # current room, people in view, last frame time
sudo loginctl enable-linger $USER         # keep it running after you log out
```

