# Lesson 8b — Fair scheduling: how Audrey shares one GPU

**Estimated time:** 30-45 minutes if you read with the source files open.

**Goal:** by the end of this lesson, you can answer *"when several requests want
the GPU at once, who goes next, and how does Audrey divide its time between
people, and between chat and background work?"*

[Lesson 7](lesson-07-calling-models.md) showed a local model call waiting for the
GPU gate before it reaches Ollama, and a cloud call going straight through. This
lesson is about that wait. Audrey runs one local generation at a time by
default, while people chat, bots call the API and agents work through their
tasks. Two queues decide who goes next: One limits how much each person can
start, and the other divides the GPU's time between people, and between work
someone is waiting for and work nobody is watching.

## 1. Context

### 1.1 One GPU, many callers

A local model call holds the GPU for seconds, sometimes minutes, and a deep
answer makes several in a row. By default Audrey runs one local generation at a
time (`gpu.concurrency`): A second model running alongside would compete for the
same GPU memory, and switching models means loading new weights. Meanwhile,
local calls come from many places:

| Local model calls from | Treated as |
|---|---|
| Chat turns in the browser, and bots on `/v1` | interactive |
| A new conversation's title, generated after its first answer | interactive |
| Image descriptions, including frames from an uploaded video | interactive |
| Agents working through a saved task, and page watches checking a page on a schedule | background |
| The app's search, indexing saved conversations and documents | background |

Interactive work has someone waiting for it; this lesson calls all of it chat
for short. Background work runs on its own, and a few seconds either way don't
matter to it.

A plain first-come, first-served line would get this wrong in three ways:

- **One person's backlog would hold up everyone.** With five of Alice's deep
  questions queued, Bob's quick question would wait for all of them.
- **Background work would hold up chat.** An agent's long task queued ahead of a
  chat would keep the person at the screen waiting for work nobody is watching.
  Putting chat strictly first fails the other way: Under steady chat, an agent
  would never run.
- **Nothing would limit how much one caller can start.** A runaway script could
  park hundreds of requests inside Audrey, each holding memory and a connection.

### 1.2 Two queues

```text
a request (one person; chat or background)
 -> per-user cap   a few of this person's requests at a time      inflight.py
     -> the request runs: routing, retrieval, tools, ...
         -> each local model call
             -> GPU gate   one generation at a time; who's next?  fair_gate.py
                 -> Ollama
```

- **The per-user cap** limits how many of one person's requests are in flight at
  once, three by default. The next one waits at the door. It doesn't fail. Chat
  goes first there, unless background work has waited long enough, 30 seconds
  by default.
- **The GPU gate** decides who uses the GPU next, by how much time each has
  already had. When chat and background work are both waiting, background work
  gets about a fifth of the GPU's time, and chat gets the rest. Within each
  kind, the person who has used the least time goes next, so one person's long
  queue doesn't push anyone else back.

In short: The cap limits a person, and the gate divides the machine's time.
Neither queue interrupts a generation that has started. Both only decide who
goes next when a slot comes free.

Lesson 1 met both kinds of slot, and the rule that a slot has to come back however
a request ends. Keeping that rule is harder than it looks, and §2.6 shows why.

### 1.3 The files

| Job | File |
|---|---|
| The GPU gate: waiting lists, handing slots on, cancellation | [`fair_gate.py`](../../src/audrey/pipeline/fair_gate.py) |
| Who's next on the GPU: the time each kind and each person has used | [`gpu_sharing.py`](../../src/audrey/pipeline/gpu_sharing.py) |
| The per-user cap, and the permit background work gives back | [`inflight.py`](../../src/audrey/routes/inflight.py) |
| Whether work is interactive or background, and the settings' limits | [`scheduling.py`](../../src/audrey/scheduling.py) |
| How agents and watches wait for both queues | [`background_admission.py`](../../src/audrey/background_admission.py) |
| Building one gate and one cap for the whole process | [`main.py:153`](../../src/audrey/main.py#L153 'gate = FairLocalGate(') |
| The settings | [`config.yaml:1287`](../../config.yaml#L1287 'gpu:') |

## 2. Read-along

### 2.1 Who takes what, and when

Startup builds one gate and one per-user registry, and every request shares
them. The two are taken at different depths:

- **A per-user slot: once per request, around all of it.** A chat turn takes one
  before the pipeline starts and keeps it until the answer is finished
  ([`pipeline.py:328`](../../src/audrey/routes/openai/pipeline.py#L328 'async with inflight.slot(user_id):')),
  whether the turn goes fast or deep, to a local model or a cloud one. A
  direct-model chat
  ([`runs.py:493`](../../src/audrey/routes/app/runs.py#L493 'async with app.state.inflight.slot(user_id):')),
  a `/v1` request, a new title and each frame of an uploaded video
  ([`media.py:135`](../../src/audrey/routes/media.py#L135 'async with app.state.inflight.slot(req.user):'))
  take one the same way.
- **The GPU gate: once per local generation, around only that call.** A deep
  answer's workers, its synthesis and each round of a tool loop take the gate
  for one generation and give it back.

```text
one deep answer          holds one per-user slot from start to finish
  worker 1               takes the gate for one generation, then gives it back
  worker 2               the same
  a worker's web search  no gate: other people's calls use the GPU meanwhile
  synthesis              takes the gate for one generation
```

Tool calls run between a loop's rounds, outside the gate
([`_gate_ctx`](../../src/audrey/pipeline/react.py#L556)), so a slow web search
never holds the GPU. The price is that someone else's call can slip in between
rounds, and Ollama may have to load the first model again.

Three more rules complete the picture:

- **Cloud calls skip the gate, but not the cap.** They run on someone else's
  hardware, so they use no GPU time. They still count toward how many of a
  person's requests are in flight.
- **Both queues know people by their storage namespace** (Lesson 6b). Every
  caller passes the same id, so a person's chats, their bots, their video's
  frames and their agents all queue as one person.
- **The router and embeddings have rules of their own.** The router's
  classification from Lesson 8 takes the gate only if a slot is free at that
  moment
  ([`classify.py:324`](../../src/audrey/pipeline/classify.py#L324 'async with (gate.acquire(router_model')).
  If the GPU is busy, Audrey routes by keywords instead, so no chat waits in
  line just to be routed. The app's search takes the gate for its embeddings,
  and knowledge-base embeddings don't. `AUDREY_CPU_EMBEDDINGS` moves embeddings
  to a separate CPU Ollama, where search waits in a queue of its own
  ([`main.py:247-256`](../../src/audrey/main.py#L247-L256 'embedding_client = ollama')).

### 2.2 The gate shares time between people

A plain semaphore can count slots, but it always wakes the longest waiter, and
there's no way to tell it "skip Alice this time". So the gate keeps its own
waiting lists ([`FairLocalGate`](../../src/audrey/pipeline/fair_gate.py#L56)):
one queue per person, in an ordered dictionary. Each waiter parks on an asyncio
future, an object one task waits on until another gives it a result, and the
gate gives a waiter its turn by setting that result.

Taking a slot is one locked step
([`fair_gate.py:102`](../../src/audrey/pipeline/fair_gate.py#L102 '# Availability and enqueue must be one transition')):
A free slot with nobody waiting is taken at once. Otherwise the caller joins the
end of that person's queue, or gets an error if, like the router, it mustn't
wait. If checking and joining were two steps, a release could land between them,
and the caller would sit in a queue that nobody would look at again.

Giving a slot back ([`_release`](../../src/audrey/pipeline/fair_gate.py#L174))
hands it straight to the next waiter. It never becomes free in between, so a
newcomer can't take it from under people who were already waiting. The choice
goes like this:

```text
a slot comes back
 -> drop waiters whose request was cancelled
 -> nobody left?    the slot becomes free
 -> which kind?     chat or background work, by the time each has had (§2.3)
 -> which person?   the one waiting for that kind who has used the least time
 -> which request?  that person's oldest waiter of that kind
```

[`GpuSharing`](../../src/audrey/pipeline/gpu_sharing.py#L42) keeps the score:
how long each person's turns of each kind have held the GPU since it was last
idle, model loading included. Say Alice has three calls waiting, and Bob arrives
with one while Alice's first is running. When it finishes, Alice has used 20
seconds and Bob none, so Bob goes next, and his short questions keep going first
while his total stays below hers. The gate evens out time, not turns: Ten
waiting calls don't earn Alice ten turns in a row.

Two adjustments keep this fair through a long busy stretch
([`choose`](../../src/audrey/pipeline/gpu_sharing.py#L109)). Someone new, or
back after a break, starts level with the least-served person waiting, not at
zero. And once someone has waited longer than `background_aging_seconds`, the
extra wait comes off their total, so a stream of newcomers can't keep a heavy
user out forever. A last tie-break favors a call for the model that just ran,
which saves Ollama a reload.

### 2.3 Chat and background work share by time

A request can't choose its own kind. Trusted server code marks background work,
by setting a context variable that every call made inside the block can read
([`local_workload`](../../src/audrey/scheduling.py#L38)). Agents' steps and
watches' checks run inside that block
([`background_admission.py:28`](../../src/audrey/background_admission.py#L28 'with local_workload("background", queued_at=queued_at):')),
and so does the search's indexing
([`content_search_semantic.py:110`](../../src/audrey/content_search_semantic.py#L110 'with local_workload("background"):')).
Everything else is chat, the default, and nothing a browser sends can change it.

When both kinds are waiting, the gate aims to give background work
`background_gpu_share` of the GPU's time, a fifth by default. A running balance
tracks this ([`_credit`](../../src/audrey/pipeline/gpu_sharing.py#L105)): With
the default share, each second of chat adds 0.2 and each second of background
work takes away 0.8, counting turns given out while both kinds were waiting. The
two cancel out at exactly a fifth, so a positive balance means background work
is owed time. When a slot comes back, the gate picks the kind first
([`gpu_sharing.py:116-129`](../../src/audrey/pipeline/gpu_sharing.py#L116-L129)):

```python
if not chats or not agents:
    candidates, reason = chats or agents, "alone"
else:
    balance = self._balance + sum(self._credit(t, now) for t in self._running if t.contested)
    overdue = [t for t in agents if now - t.enqueued_at >= self.aging]
    if balance > 1e-9:
        candidates, reason = agents, "share"
    elif (overdue and self._last_workload != "background"
          and balance >= -self.share * self.aging):
        candidates, reason = overdue, "aging"
    else:
        candidates, reason = chats, "chat"
```

`chats` and `agents` hold each person's first waiting call of each kind; all
background work counts as `agents` here. In order:

- **Only one kind is waiting:** It goes. Such a turn can pay off what's owed but
  never builds up credit, so a quiet stretch can't bank time for a busy one.
- **Background work is owed time:** It goes next.
- **Background work has waited `background_aging_seconds`:** It may go early,
  borrowing up to the credit one aging interval of chat would earn, though not
  right after another background turn. Its age counts from when it first asked
  for a slot and survives the retries in §2.5, so chats can't keep resetting it.
- **Otherwise:** Chat goes.

The share is a target over many turns, not a timer: The policy acts only when a
slot comes back, and the running generation always finishes. It also means a
chat can wait for background work. When background work is owed time, the next
slot goes to it, and a chat that arrives meanwhile waits for that one turn.

### 2.4 The per-user cap

Each person gets a small semaphore of their own, created at their first request
and sized by `max_inflight_per_user`
([`_PrioritySemaphore`](../../src/audrey/routes/inflight.py#L73)). A request
over the cap waits for one of the person's earlier requests to finish. It isn't
refused, so a bot needs no retry logic. When a slot comes free, the semaphore
uses a simpler rule than the gate's
([`_wake_next`](../../src/audrey/routes/inflight.py#L140)): Chat, and background
work that has waited `background_aging_seconds`, go first, in the order they
arrived.

The registry keeps those semaphores in a map ordered by last use
([`UserInflightRegistry`](../../src/audrey/routes/inflight.py#L158)), for up to
`max_tracked_users` people. When the map is full, it drops the least recently
used person with nothing in flight
([`_reserve`](../../src/audrey/routes/inflight.py#L187)). Dropping someone with
a request in flight would hand their next request a fresh semaphore and let them
exceed their cap, so a request counts as in flight from the moment `_reserve`
hands it the semaphore, before it starts waiting. If everyone tracked has
something in flight, the registry goes over its limit and logs a warning rather
than make anyone wait: The limit is a soft one.

### 2.5 Background work gives its place back

Holding a per-user slot while waiting for the GPU causes a problem of its own.
Picture Alice's agent in a Work step, holding her only per-user slot (the cap can
be set to 1) and waiting for the GPU behind Bob's answer. Alice sends a chat. At
the gate, her chat would usually go first (§2.3), but it never gets there: It's
stuck at the door, behind the very call it would have passed.

So background calls enter both queues through
[`BackgroundGenerationGate`](../../src/audrey/background_admission.py#L13),
which holds the per-user slot on a **permit**: an agreement to hand the slot
back if its owner's chat starts waiting.

```text
a background call
 -> takes a per-user slot, with a give-way permit
 -> waits for the GPU, and listens for "give way" at the same time
      the GPU comes first     -> mark the permit running, then generate;
                                 nothing can take the slot back now
      "give way" comes first  -> leave the GPU queue, return the per-user slot,
                                 and start again with the same age
```

The per-user semaphore sends "give way" when a chat starts waiting there. It
signals every permit of that person's that hasn't started its generation and
hasn't aged
([`_notify_background_permits`](../../src/audrey/routes/inflight.py#L129)).
Aged work keeps its place, which stops a busy person's chats from sending their
own agent back to the start forever.

The GPU grant and the "give way" signal can arrive together.
[`mark_running`](../../src/audrey/routes/inflight.py#L59) settles it before the
model call starts: If "give way" has already fired, the call gives the GPU slot
back and retries, so a call whose permit was taken back never runs. Once a
permit is marked running, its generation finishes uninterrupted.

### 2.6 Cancellation: giving back what you hold

A request can stop at any moment: Someone presses Stop or closes the tab, a
timeout fires, or the process shuts down. Whatever the moment, both queues have
to end up with the right number of free slots. There are three cases:

```text
cancelled while generating          the finally block hands the slot on
cancelled while waiting             the waiter leaves its queue; a release
                                    that runs first sweeps it out anyway (§2.2)
cancelled just after being picked   the slot is already the waiter's, so it
                                    must hand the slot on, or nobody will
```

The third case is the subtle one. The gate picks a waiter by setting its
future's result, but the task notices only when the event loop next runs it. If
it's cancelled in between, it wakes with the cancellation instead. The slot is
already counted as given, and the `async with` body never started, so no
`finally` block will hand it on. With one slot, every later local generation
would wait forever, and Audrey would stop answering until a restart. The
cancellation handler checks for this
([`fair_gate.py:124-140`](../../src/audrey/pipeline/fair_gate.py#L124-L140)):

```python
except asyncio.CancelledError:
    # Cancellation of the queued await cancels its Future. If
    # dispatch already set a result, we own a slot and must
    # transfer it even though the context body never started.
    async with self._lock:
        was_granted = fut.done() and not fut.cancelled()
        ...
    if was_granted:
        await self._release(turn)
    raise
```

The per-user semaphore makes the same check
([`inflight.py:101`](../../src/audrey/routes/inflight.py#L101 'except BaseException:')).
The background adapter runs its cleanup in a shielded task, so a second
cancellation, such as shutdown arriving during a timeout, can't stop it partway
([`background_admission.py:52`](../../src/audrey/background_admission.py#L52 'cleanup = asyncio.create_task(')).

Both queues, and the gate's time records, live in memory in Audrey's single
backend process. A restart empties them, and that's correct: Everything that was
waiting stopped with the process, and Lesson 6a's startup recovery settles the
runs it left behind. A second backend process would keep queues of its own, and
the two would share the GPU without knowing about each other.

### 2.7 The settings

All five live in
[`config.yaml:1287-1310`](../../config.yaml#L1287-L1310 'gpu:'):

| Setting | Default | What it decides |
|---|---|---|
| `gpu.concurrency` | 1 | how many local generations run at once |
| `fairness.background_gpu_share` | 0.20 | background work's share of GPU time while both kinds are waiting |
| `fairness.background_aging_seconds` | 30 | how long a wait takes to count as overdue, at the cap and at the gate |
| `fairness.max_inflight_per_user` | 3 | how many of one person's requests are in flight at once |
| `fairness.max_tracked_users` | 1024 | the soft limit on people the cap keeps track of |

Raising `gpu.concurrency` lets that many generations run side by side, under
the same sharing rules. Whether it helps depends on the hardware: Two different
models may not fit in GPU memory together, and Ollama swapping weights between
them can cost more than running in parallel saves.

Startup checks the aging setting (above 0, at most 300 seconds) and the share
(strictly between 0 and 1)
([`LocalSchedulingSettings`](../../src/audrey/scheduling.py#L19)), so a bad
value stops Audrey from starting rather than quietly changing the queues.

Readiness reports plain counts, such as the slots in use and how many chat and
background calls are waiting
([`pressure_snapshot`](../../src/audrey/pipeline/fair_gate.py#L260)), never who
is waiting. Metrics record GPU seconds and turns by kind and by the reason each
turn was chosen
([`fair_gate.py:196`](../../src/audrey/pipeline/fair_gate.py#L196 'gpu_slot_seconds.labels(')),
which shows whether background work really got its share.

## 3. Comprehension questions

**1. Alice already has three answers in progress, the default cap, and sends a
fourth question from another conversation. A moment later, Bob sends his first.
Who waits, where, and for what?**

Alice's fourth question waits at the per-user cap until one of her three
finishes. It isn't refused (§2.4). Bob's request goes straight through the door.
At the gate, his first local call goes ahead of Alice's waiting calls, because
he has used less GPU time than she has (§2.2). He still waits for the generation
that's already running.

**2. Bob's agent is in a Work step, waiting for the GPU, when Bob sends a chat.
The per-user cap is set to 1. What happens to each?**

The chat starts waiting at Bob's per-user semaphore, which tells the agent's
permit to give way. The agent leaves the GPU queue and hands back the slot. The
chat takes it and waits at the gate as chat (§2.3, §2.5). The agent tries again
with its original age, so it can't be pushed back forever. Had the agent's
generation already started, the chat would wait for it to finish: Nothing
running is interrupted.

**3. Several people chat steadily all afternoon while an agent works through a
long task. How is the GPU divided, and does a chat ever wait for the agent?**

The agent gets about a fifth of the GPU's time, and the chats share the rest by
time used (§2.2, §2.3). Once the agent is owed time, the next free slot goes to
it, so yes: A chat can wait for one agent turn. Nothing running is interrupted
either way.

**4. Alice presses Stop at the instant the gate picks her waiting call. What
could go wrong, and what prevents it?**

Her call is cancelled after the gate gave it the slot but before her task
resumed. The `async with` body never starts, so its `finally` never runs, and
the slot would count as in use forever. With one GPU slot, every later local
generation would wait for good. The cancellation handler sees that its future
already has a result, and hands the slot on (§2.6).

**5. A bot sends a burst of requests with Bob's token, all to a cloud model.
What limits it, and whose chats does it slow down?**

The per-user cap: Only a few of Bob's requests are in flight at once, and the
rest wait at the door (§2.4). Cloud calls skip the GPU gate, so the burst takes
no GPU time from anyone (§2.1). The only person it slows is Bob, whose own chats
now wait for per-user slots behind his bot's requests.

## When you're ready for the next lesson

[Lesson 9 — Deep mode and research mode](lesson-09-deep-mode.md) opens the deep
path that Lesson 8 routes into: the planner, the panel of workers that take
turns at this lesson's gate, synthesis and reflect, and research mode, which
checks claims before one writer answers.
