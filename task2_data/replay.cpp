#include "../fast_replay.cpp"

// Replay the recorded prefix under the existing Board's legality checks.
// Save compact board snapshots and three move-level rule statistics.
extern "C" int task2_replay(const int16_t* points, const uint8_t* colors, int length,
                            const int16_t* selected, int snapshots, uint8_t* boards,
                            float* stats) {
    Board board;
    board.init_empty();
    int frame = 0;
    int stones = 0;
    for (int t = 0; t < length; ++t) {
        if (frame < snapshots && selected[frame] == t) {
            for (int p = 0; p < 361; ++p)
                boards[frame * 361 + p] = board.board[make_loc(p % 19, p / 19)];
            ++frame;
        }
        int p = points[t];
        int loc = p == 361 ? PASS_LOC : make_loc(p % 19, p / 19);
        int player = colors[t] == 0 ? BLACK : WHITE;
        if (!board.play(player, loc)) return t + 1;
        if (loc != PASS_LOC) {
            int current = 0;
            for (int i = 0; i < 361; ++i)
                current += board.board[make_loc(i % 19, i / 19)] != EMPTY;
            stats[t * 3] = stones + 1 - current;
            stats[t * 3 + 1] = board.num_liberties(loc);
            stones = current;
        }
        stats[t * 3 + 2] = stones;
    }
    return 0;
}
