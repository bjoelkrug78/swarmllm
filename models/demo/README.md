# The demo model

A small pre-trained model, so that you can try loading a model into a swarm (`push`) and talking to it (`ask`, `chat`) without training anything first.

| | |
|---|---|
| shape | byte-level (256 symbols, no tokenizer), 4 layers, d = 128, 4 heads, context 128, MLP 512: **869,504 parameters**, 3.5 MB (`cluster.txt`: `config 256 128 4 4 128 512` = vocabulary, d, layers, heads, ctx, ff) |
| trained on | `corpus.txt` in this directory: the text of this project when the model was made (`LICENSE`, `README.md`, `docs/DESIGN.md`, `src/*.hpp`, `tools/main.cpp` - 633,167 bytes, all MIT-licensed) |
| how | from scratch, by synczero on one machine: 6,000 steps of batch 8 x 128 bytes (about ten passes over the text), learning rate 3e-3 with the default warm-up and cosine decay, seed 1 - four minutes. (With the arithmetic of before `portable-1`, see [Portable numerics](../../README.md#portable-numerics): training again with today's code gives other weights of the same quality. The weights in this directory are what the fingerprint and the tests refer to.) |
| quality | 1.95 bits per byte on held-out text (the last 5% of `corpus.txt`; 8 would be guessing) |
| fingerprint | `651c34c10cf9188a` (`synczero sum models/demo`; also in `fingerprint.txt`, checked by `tests/demo_model_demo.sh`) |

It is a **base model**: it continues text, it does not answer questions. What it learned is what this project's files *look like*: lists of `#include` lines, C++ with the right punctuation, Markdown with this project's vocabulary - fluent in form, empty in meaning.
For example (`--temperature 0.7`, so yours will differ):

    $ ./build/synczero sample models/demo --prompt "#include <" --n 200 --temp 0.7
    #include <cstdlib>
    #include <cstdexcept>
    #include <mutex>
    #include <untime>
    #include <unistd.h>
    #include <string>

## Use it

    ./build/synczero sample models/demo --prompt "#include <" --n 200 --temp 0.7        # on its own, no swarm and no server
    ./build/synczero serve  models/demo --port 8080                                        # behind the HTTP API, one process; then: ask --node 127.0.0.1:8080 ...

Into a swarm of its shape (the swarm must have been created with `--d 128 --heads 4 --layers 4 --ctx 128`; the first node's owner key signs the push):

    export SYNCZERO_OWNER_KEY=/tmp/swarm/n1/owner.key
    ./build/synczero push models/demo
    ./build/synczero ask "#include <" --max-tokens 100 --temperature 0.7

The README's *Getting started* chapter does this step by step.

## Make it again

    ./build/synczero init  /tmp/demo --nodes 1 --d 128 --heads 4 --layers 4 --ctx 128 --seed 1
    ./build/synczero train /tmp/demo --data models/demo/corpus.txt --steps 6000 --batch 8 --lr 3e-3
    ./build/synczero sum   /tmp/demo        # 651c34c10cf9188a - the same weights, bit for bit, on any machine and with any number of threads

Training the same model *across a swarm* (`dtrain` instead of `train`) gives the same weights as training it on one machine: the project's central promise, checked by `tests/dtrain_demo.sh` and in the README's *Getting started*, step 7.

## A better model

The enwik8 model (10.6M parameters, trained on 100 MB of Wikipedia, 1.49 bits/byte) is not checked in: it is 44 MB, and Wikipedia text is under a share-alike licence. Train your own with `synczero train` on text you may use,
then load it the same way; the swarm must be created with the new model's shape (`cat MODEL/cluster.txt`).
