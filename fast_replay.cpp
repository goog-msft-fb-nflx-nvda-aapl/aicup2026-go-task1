// Pure C++17 exact port of KataGo's python/katago/game/board.py + features.py
// for 19x19 Chinese-rules HumanSL feature extraction (bit-for-bit identical).
// KataGo source attribution and license: licenses/KATAGO_SOURCE_LICENSE.txt.
//
// Compile on Linux/Kaggle (takes ~2s):
//   g++ -O3 -march=native -shared -fPIC -std=c++17 -o /tmp/task1/libfast_replay.so fast_replay.cpp

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

namespace {

constexpr int XSIZE = 19;
constexpr int YSIZE = 19;
constexpr int DY = 20;
constexpr int ARRSIZE = (XSIZE + 1) * (YSIZE + 2) + 1;  // 421
constexpr int EMPTY = 0;
constexpr int BLACK = 1;
constexpr int WHITE = 2;
constexpr int WALL = 3;
constexpr int PASS_LOC = 0;
constexpr int ADJ[4] = {-DY, -1, 1, DY};

inline int get_opp(int pla) { return 3 - pla; }
inline int make_loc(int x, int y) { return (x + 1) + DY * (y + 1); }
inline int loc_x(int loc) { return (loc % DY) - 1; }
inline int loc_y(int loc) { return (loc / DY) - 1; }
inline int loc_to_tensor_pos(int loc) {
    if (loc == PASS_LOC) return 361;
    return loc_y(loc) * 19 + loc_x(loc);
}

struct UndoRecord {
    int pla;
    int loc;
    int old_ko;
    int capDirs[4];
    int numCapDirs;
    bool selfCap;
};

struct Board {
    int pla;
    int simple_ko_point;
    int8_t board[ARRSIZE];
    int16_t group_head[ARRSIZE];
    int16_t group_stone_count[ARRSIZE];
    int16_t group_liberty_count[ARRSIZE];
    int16_t group_next[ARRSIZE];
    int16_t group_prev[ARRSIZE];

    void init_empty() {
        pla = BLACK;
        simple_ko_point = -1;
        std::memset(board, 0, sizeof(board));
        std::memset(group_head, 0, sizeof(group_head));
        std::memset(group_stone_count, 0, sizeof(group_stone_count));
        std::memset(group_liberty_count, 0, sizeof(group_liberty_count));
        std::memset(group_next, 0, sizeof(group_next));
        std::memset(group_prev, 0, sizeof(group_prev));
        for (int i = -1; i <= XSIZE; ++i) {
            board[make_loc(i, -1)] = WALL;
            board[make_loc(i, YSIZE)] = WALL;
        }
        for (int i = -1; i <= YSIZE; ++i) {
            board[make_loc(-1, i)] = WALL;
            board[make_loc(XSIZE, i)] = WALL;
        }
        group_head[0] = -1;
        group_next[0] = -1;
        group_prev[0] = -1;
    }

    inline bool is_on_board(int loc) const {
        return loc >= 0 && loc < ARRSIZE && board[loc] != WALL;
    }

    inline int num_liberties(int loc) const {
        int s = board[loc];
        if (s == EMPTY || s == WALL) return 0;
        return group_liberty_count[group_head[loc]];
    }

    inline bool is_adjacent(int loc1, int loc2) const {
        return loc1 == loc2 + ADJ[0] || loc1 == loc2 + ADJ[1] ||
               loc1 == loc2 + ADJ[2] || loc1 == loc2 + ADJ[3];
    }

    inline bool is_group_adjacent(int head, int loc) const {
        return group_head[loc + ADJ[0]] == head ||
               group_head[loc + ADJ[1]] == head ||
               group_head[loc + ADJ[2]] == head ||
               group_head[loc + ADJ[3]] == head;
    }

    inline int countImmediateLiberties(int loc) const {
        int c = 0;
        if (board[loc + ADJ[0]] == EMPTY) ++c;
        if (board[loc + ADJ[1]] == EMPTY) ++c;
        if (board[loc + ADJ[2]] == EMPTY) ++c;
        if (board[loc + ADJ[3]] == EMPTY) ++c;
        return c;
    }

    inline bool would_be_single_stone_suicide(int p, int loc) const {
        int opp = get_opp(p);
        int a0 = loc + ADJ[0], a1 = loc + ADJ[1], a2 = loc + ADJ[2], a3 = loc + ADJ[3];
        if (board[a0] == EMPTY || (board[a0] == opp && group_liberty_count[group_head[a0]] == 1) ||
            board[a1] == EMPTY || (board[a1] == opp && group_liberty_count[group_head[a1]] == 1) ||
            board[a2] == EMPTY || (board[a2] == opp && group_liberty_count[group_head[a2]] == 1) ||
            board[a3] == EMPTY || (board[a3] == opp && group_liberty_count[group_head[a3]] == 1)) {
            return false;
        }
        if (board[a0] == p || board[a1] == p || board[a2] == p || board[a3] == p) {
            return false;
        }
        return true;
    }

    inline bool would_be_legal(int p, int loc) const {
        if (p != BLACK && p != WHITE) return false;
        if (loc == PASS_LOC) return true;
        if (!is_on_board(loc)) return false;
        if (board[loc] != EMPTY) return false;
        if (would_be_single_stone_suicide(p, loc)) return false;
        if (loc == simple_ko_point) return false;
        return true;
    }

    void changeSurroundingLiberties(int loc, int p, int delta) {
        int a0 = loc + ADJ[0], a1 = loc + ADJ[1], a2 = loc + ADJ[2], a3 = loc + ADJ[3];
        int h0 = group_head[a0], h1 = group_head[a1], h2 = group_head[a2], h3 = group_head[a3];
        if (board[a0] == p) group_liberty_count[h0] += delta;
        if (board[a1] == p && h1 != h0) group_liberty_count[h1] += delta;
        if (board[a2] == p && h2 != h0 && h2 != h1) group_liberty_count[h2] += delta;
        if (board[a3] == p && h3 != h0 && h3 != h1 && h3 != h2) group_liberty_count[h3] += delta;
    }

    void merge_unsafe(int loc0, int loc1) {
        int parent, child;
        if (group_stone_count[group_head[loc0]] >= group_stone_count[group_head[loc1]]) {
            parent = loc0;
            child = loc1;
        } else {
            child = loc0;
            parent = loc1;
        }
        int phead = group_head[parent];
        int chead = group_head[child];
        if (phead == chead) return;

        int new_stone_count = group_stone_count[phead] + group_stone_count[chead];
        int new_liberties = group_liberty_count[phead];
        int loc = child;
        while (true) {
            int a0 = loc + ADJ[0], a1 = loc + ADJ[1], a2 = loc + ADJ[2], a3 = loc + ADJ[3];
            if (board[a0] == EMPTY && !is_group_adjacent(phead, a0)) ++new_liberties;
            if (board[a1] == EMPTY && !is_group_adjacent(phead, a1)) ++new_liberties;
            if (board[a2] == EMPTY && !is_group_adjacent(phead, a2)) ++new_liberties;
            if (board[a3] == EMPTY && !is_group_adjacent(phead, a3)) ++new_liberties;
            group_head[loc] = phead;
            loc = group_next[loc];
            if (loc == child) break;
        }
        group_stone_count[chead] = 0;
        group_liberty_count[chead] = 0;
        group_stone_count[phead] = new_stone_count;
        group_liberty_count[phead] = new_liberties;

        int plast = group_prev[phead];
        int clast = group_prev[chead];
        group_next[clast] = phead;
        group_next[plast] = chead;
        group_prev[chead] = plast;
        group_prev[phead] = clast;
    }

    void remove_unsafe(int group) {
        int head = group_head[group];
        int p = board[group];
        int opp = get_opp(p);
        int loc = group;
        while (true) {
            int a0 = loc + ADJ[0], a1 = loc + ADJ[1], a2 = loc + ADJ[2], a3 = loc + ADJ[3];
            int h0 = group_head[a0], h1 = group_head[a1], h2 = group_head[a2], h3 = group_head[a3];
            if (board[a0] == opp) group_liberty_count[h0] += 1;
            if (board[a1] == opp && h1 != h0) group_liberty_count[h1] += 1;
            if (board[a2] == opp && h2 != h0 && h2 != h1) group_liberty_count[h2] += 1;
            if (board[a3] == opp && h3 != h0 && h3 != h1 && h3 != h2) group_liberty_count[h3] += 1;

            int next_loc = group_next[loc];
            board[loc] = EMPTY;
            group_head[loc] = 0;
            group_next[loc] = 0;
            group_prev[loc] = 0;
            loc = next_loc;
            if (loc == group) break;
        }
        group_stone_count[head] = 0;
        group_liberty_count[head] = 0;
    }

    void add_unsafe(int p, int loc) {
        int opp = get_opp(p);
        board[loc] = p;
        group_head[loc] = loc;
        group_stone_count[loc] = 1;
        int libs = 0;
        for (int i = 0; i < 4; ++i) {
            if (board[loc + ADJ[i]] == EMPTY) ++libs;
        }
        group_liberty_count[loc] = libs;
        group_next[loc] = loc;
        group_prev[loc] = loc;

        int a0 = loc + ADJ[0], a1 = loc + ADJ[1], a2 = loc + ADJ[2], a3 = loc + ADJ[3];
        int h0 = group_head[a0], h1 = group_head[a1], h2 = group_head[a2], h3 = group_head[a3];
        if (board[a0] == BLACK || board[a0] == WHITE) group_liberty_count[h0] -= 1;
        if ((board[a1] == BLACK || board[a1] == WHITE) && h1 != h0) group_liberty_count[h1] -= 1;
        if ((board[a2] == BLACK || board[a2] == WHITE) && h2 != h0 && h2 != h1) group_liberty_count[h2] -= 1;
        if ((board[a3] == BLACK || board[a3] == WHITE) && h3 != h0 && h3 != h1 && h3 != h2) group_liberty_count[h3] -= 1;

        if (board[a0] == p) merge_unsafe(loc, a0);
        if (board[a1] == p) merge_unsafe(loc, a1);
        if (board[a2] == p) merge_unsafe(loc, a2);
        if (board[a3] == p) merge_unsafe(loc, a3);

        int opp_captured = 0;
        int caploc = 0;
        if (board[a0] == opp && group_liberty_count[group_head[a0]] == 0) {
            opp_captured += group_stone_count[group_head[a0]];
            caploc = a0;
            remove_unsafe(a0);
        }
        if (board[a1] == opp && group_liberty_count[group_head[a1]] == 0) {
            opp_captured += group_stone_count[group_head[a1]];
            caploc = a1;
            remove_unsafe(a1);
        }
        if (board[a2] == opp && group_liberty_count[group_head[a2]] == 0) {
            opp_captured += group_stone_count[group_head[a2]];
            caploc = a2;
            remove_unsafe(a2);
        }
        if (board[a3] == opp && group_liberty_count[group_head[a3]] == 0) {
            opp_captured += group_stone_count[group_head[a3]];
            caploc = a3;
            remove_unsafe(a3);
        }

        if (group_liberty_count[group_head[loc]] == 0) {
            remove_unsafe(loc);
        }

        if (opp_captured == 1 &&
            group_stone_count[group_head[loc]] == 1 &&
            group_liberty_count[group_head[loc]] == 1) {
            simple_ko_point = caploc;
        } else {
            simple_ko_point = -1;
        }
    }

    inline void playUnsafe(int p, int loc) {
        if (loc == PASS_LOC) {
            simple_ko_point = -1;
            pla = get_opp(p);
        } else {
            add_unsafe(p, loc);
            pla = get_opp(p);
        }
    }

    bool play(int p, int loc) {
        if (!would_be_legal(p, loc)) return false;
        playUnsafe(p, loc);
        return true;
    }

    int floodFillStonesHelper(int head, int tailTarget, int loc, int p) {
        board[loc] = p;
        group_head[loc] = head;
        group_stone_count[head] += 1;
        group_next[loc] = tailTarget;
        group_prev[tailTarget] = loc;
        changeSurroundingLiberties(loc, get_opp(p), -1);
        int nextTailTarget = loc;
        for (int i = 0; i < 4; ++i) {
            int adj = loc + ADJ[i];
            if (board[adj] == EMPTY) {
                nextTailTarget = floodFillStonesHelper(head, nextTailTarget, adj, p);
            }
        }
        return nextTailTarget;
    }

    void floodFillStones(int p, int loc) {
        int head = loc;
        group_liberty_count[head] = 0;
        group_stone_count[head] = 0;
        int front = floodFillStonesHelper(head, head, head, p);
        group_next[head] = front;
        group_prev[front] = head;
    }

    int rebuildChainHelper(int head, int tailTarget, int loc, int p) {
        for (int i = 0; i < 4; ++i) {
            int adj = loc + ADJ[i];
            if (board[adj] == EMPTY && !is_group_adjacent(head, adj)) {
                group_liberty_count[head] += 1;
            }
        }
        group_head[loc] = head;
        group_stone_count[head] += 1;
        group_next[loc] = tailTarget;
        group_prev[tailTarget] = loc;
        int nextTailTarget = loc;
        for (int i = 0; i < 4; ++i) {
            int adj = loc + ADJ[i];
            if (board[adj] == p && group_head[adj] != head) {
                nextTailTarget = rebuildChainHelper(head, nextTailTarget, adj, p);
            }
        }
        return nextTailTarget;
    }

    void rebuildChain(int p, int loc) {
        int head = loc;
        group_liberty_count[head] = 0;
        group_stone_count[head] = 0;
        int front = rebuildChainHelper(head, head, head, p);
        group_next[head] = front;
        group_prev[front] = head;
    }

    UndoRecord playRecordedUnsafe(int p, int loc) {
        UndoRecord rec;
        rec.pla = p;
        rec.loc = loc;
        rec.old_ko = simple_ko_point;
        rec.numCapDirs = 0;
        int opp = get_opp(p);
        for (int i = 0; i < 4; ++i) {
            int adj = loc + ADJ[i];
            if (board[adj] == opp && group_liberty_count[group_head[adj]] == 1) {
                rec.capDirs[rec.numCapDirs++] = i;
            }
        }
        playUnsafe(p, loc);
        rec.selfCap = (board[loc] == EMPTY);
        return rec;
    }

    void undo(const UndoRecord& rec) {
        int p = rec.pla;
        int loc = rec.loc;
        int opp = get_opp(p);
        simple_ko_point = rec.old_ko;
        pla = p;
        if (loc == PASS_LOC) return;

        for (int i = 0; i < rec.numCapDirs; ++i) {
            int adj = loc + ADJ[rec.capDirs[i]];
            if (board[adj] == EMPTY) {
                floodFillStones(opp, adj);
            }
        }
        if (rec.selfCap) {
            floodFillStones(p, loc);
        }

        board[loc] = EMPTY;
        int head = group_head[loc];
        int stone_count = group_stone_count[head];
        group_stone_count[head] = 0;
        group_liberty_count[head] = 0;

        changeSurroundingLiberties(loc, opp, +1);

        if (stone_count > 1) {
            int cur = loc;
            while (true) {
                group_head[cur] = PASS_LOC;
                cur = group_next[cur];
                if (cur == loc) break;
            }
            for (int i = 0; i < 4; ++i) {
                int adj = loc + ADJ[i];
                if (board[adj] == p && group_head[adj] == PASS_LOC) {
                    rebuildChain(p, adj);
                }
            }
        }
        group_head[loc] = 0;
        group_next[loc] = 0;
        group_prev[loc] = 0;
    }

    void findLiberties(int loc, std::vector<int>& buf) const {
        int cur = loc;
        while (true) {
            for (int i = 0; i < 4; ++i) {
                int lib = cur + ADJ[i];
                if (board[lib] == EMPTY) {
                    if (std::find(buf.begin(), buf.end(), lib) == buf.end()) {
                        buf.push_back(lib);
                    }
                }
            }
            cur = group_next[cur];
            if (cur == loc) break;
        }
    }

    void findLibertyGainingCaptures(int loc, std::vector<int>& buf) const {
        int p = board[loc];
        int opp = get_opp(p);
        int checked[64];
        int numChecked = 0;
        int cur = loc;
        while (true) {
            for (int i = 0; i < 4; ++i) {
                int adj = cur + ADJ[i];
                if (board[adj] == opp) {
                    int head = group_head[adj];
                    if (group_liberty_count[head] == 1) {
                        bool found = false;
                        for (int j = 0; j < numChecked; ++j) {
                            if (checked[j] == head) { found = true; break; }
                        }
                        if (!found) {
                            findLiberties(adj, buf);
                            if (numChecked < 64) checked[numChecked++] = head;
                        }
                    }
                }
            }
            cur = group_next[cur];
            if (cur == loc) break;
        }
    }

    bool hasLibertyGainingCaptures(int loc) const {
        int p = board[loc];
        int opp = get_opp(p);
        int cur = loc;
        while (true) {
            for (int i = 0; i < 4; ++i) {
                int adj = cur + ADJ[i];
                if (board[adj] == opp && group_liberty_count[group_head[adj]] == 1) {
                    return true;
                }
            }
            cur = group_next[cur];
            if (cur == loc) break;
        }
        return false;
    }

    bool wouldBeKoCapture(int loc, int p) const {
        if (board[loc] != EMPTY) return false;
        int opp = get_opp(p);
        int oppCapLoc = -1;
        for (int i = 0; i < 4; ++i) {
            int adj = loc + ADJ[i];
            if (board[adj] != WALL && board[adj] != opp) return false;
            if (board[adj] == opp && group_liberty_count[group_head[adj]] == 1) {
                if (oppCapLoc != -1) return false;
                oppCapLoc = adj;
            }
        }
        if (oppCapLoc == -1) return false;
        return group_stone_count[group_head[oppCapLoc]] == 1;
    }

    int get_liberties_after_play(int p, int loc, int maxLibs) const {
        int opp = get_opp(p);
        int libs[8];
        int numLibs = 0;
        int capHeads[4];
        int numCapHeads = 0;

        for (int i = 0; i < 4; ++i) {
            int adj = loc + ADJ[i];
            if (board[adj] == EMPTY) {
                libs[numLibs++] = adj;
                if (numLibs >= maxLibs) return maxLibs;
            } else if (board[adj] == opp && num_liberties(adj) == 1) {
                libs[numLibs++] = adj;
                if (numLibs >= maxLibs) return maxLibs;
                int head = group_head[adj];
                bool seen = false;
                for (int j = 0; j < numCapHeads; ++j) if (capHeads[j] == head) { seen = true; break; }
                if (!seen) capHeads[numCapHeads++] = head;
            }
        }

        auto wouldBeEmpty = [&](int plib) -> bool {
            if (board[plib] == EMPTY) return true;
            if (board[plib] == opp) {
                int h = group_head[plib];
                for (int j = 0; j < numCapHeads; ++j) if (capHeads[j] == h) return true;
            }
            return false;
        };

        int connHeads[4];
        int numConnHeads = 0;
        for (int i = 0; i < 4; ++i) {
            int adj = loc + ADJ[i];
            if (board[adj] == p) {
                int head = group_head[adj];
                bool seen = false;
                for (int j = 0; j < numConnHeads; ++j) if (connHeads[j] == head) { seen = true; break; }
                if (!seen) {
                    connHeads[numConnHeads++] = head;
                    int cur = adj;
                    while (true) {
                        for (int k = 0; k < 4; ++k) {
                            int plib = cur + ADJ[k];
                            if (plib != loc && wouldBeEmpty(plib)) {
                                bool inLibs = false;
                                for (int j = 0; j < numLibs; ++j) if (libs[j] == plib) { inLibs = true; break; }
                                if (!inLibs) {
                                    libs[numLibs++] = plib;
                                    if (numLibs >= maxLibs) return maxLibs;
                                }
                            }
                        }
                        cur = group_next[cur];
                        if (cur == adj) break;
                    }
                }
            }
        }
        return numLibs;
    }

    double countHeuristicConnectionLiberties(int loc, int p) const {
        double count = 0.0;
        for (int i = 0; i < 4; ++i) {
            int adj = loc + ADJ[i];
            if (board[adj] == p) {
                double v = group_liberty_count[group_head[adj]] - 1.5;
                if (v > 0.0) count += v;
            }
        }
        return count;
    }

    bool searchIsLadderCaptured(int loc, bool defenderFirst) {
        if (!is_on_board(loc)) return false;
        if (board[loc] != BLACK && board[loc] != WHITE) return false;
        int initLibs = group_liberty_count[group_head[loc]];
        if (initLibs > 2 || (defenderFirst && initLibs > 1)) return false;

        int p = board[loc];
        int opp = get_opp(p);
        constexpr int MAX_STACK = XSIZE * YSIZE * 2;
        std::vector<std::vector<int>> moveLists(MAX_STACK);
        int moveListCur[MAX_STACK];
        UndoRecord records[MAX_STACK];
        int stackIdx = 0;
        moveListCur[0] = -1;

        bool returnValue = false;
        bool returnedFromDeeper = false;
        int saved_ko = simple_ko_point;
        if (defenderFirst) simple_ko_point = -1;

        while (true) {
            if (stackIdx <= -1) {
                simple_ko_point = saved_ko;
                return returnValue;
            }
            bool isDefender = (defenderFirst && (stackIdx % 2) == 0) ||
                              (!defenderFirst && (stackIdx % 2) == 1);

            if (moveListCur[stackIdx] == -1) {
                int libs = group_liberty_count[group_head[loc]];
                if (!isDefender && libs <= 1) {
                    returnValue = true;
                    returnedFromDeeper = true;
                    --stackIdx;
                    continue;
                }
                if (!isDefender && libs >= 3) {
                    returnValue = false;
                    returnedFromDeeper = true;
                    --stackIdx;
                    continue;
                }
                if (isDefender && libs >= 2) {
                    returnValue = false;
                    returnedFromDeeper = true;
                    --stackIdx;
                    continue;
                }
                if (isDefender && simple_ko_point != -1) {
                    returnValue = false;
                    returnedFromDeeper = true;
                    --stackIdx;
                    continue;
                }

                auto& ml = moveLists[stackIdx];
                ml.clear();
                if (isDefender) {
                    findLibertyGainingCaptures(loc, ml);
                    findLiberties(loc, ml);
                } else {
                    findLiberties(loc, ml);
                    int move0 = ml[0];
                    int move1 = ml[1];
                    double libs0 = countImmediateLiberties(move0);
                    double libs1 = countImmediateLiberties(move1);

                    if (libs0 == 0 && libs1 == 0 && wouldBeKoCapture(move0, opp) && wouldBeKoCapture(move1, opp)) {
                        if (get_liberties_after_play(p, move0, 3) <= 2 &&
                            get_liberties_after_play(p, move1, 3) <= 2) {
                            if (hasLibertyGainingCaptures(loc)) {
                                returnValue = true;
                                returnedFromDeeper = true;
                                --stackIdx;
                                continue;
                            }
                        }
                    }

                    if (!is_adjacent(move0, move1)) {
                        if (libs0 >= 3 && libs1 >= 3) {
                            returnValue = false;
                            returnedFromDeeper = true;
                            --stackIdx;
                            continue;
                        } else if (libs0 >= 3) {
                            ml.resize(1);
                            ml[0] = move0;
                        } else if (libs1 >= 3) {
                            ml.resize(1);
                            ml[0] = move1;
                        }
                    }

                    if (ml.size() > 1) {
                        libs0 += countHeuristicConnectionLiberties(move0, p);
                        libs1 += countHeuristicConnectionLiberties(move1, p);
                        if (libs1 > libs0) {
                            ml[0] = move1;
                            ml[1] = move0;
                        }
                    }
                }
                moveListCur[stackIdx] = 0;
            } else {
                if (returnedFromDeeper) {
                    undo(records[stackIdx]);
                }
                if (isDefender && !returnValue) {
                    returnedFromDeeper = true;
                    --stackIdx;
                    continue;
                }
                if (!isDefender && returnValue) {
                    returnedFromDeeper = true;
                    --stackIdx;
                    continue;
                }
                moveListCur[stackIdx] += 1;
            }

            if (moveListCur[stackIdx] >= static_cast<int>(moveLists[stackIdx].size())) {
                returnValue = isDefender;
                returnedFromDeeper = true;
                --stackIdx;
                continue;
            }

            int move = moveLists[stackIdx][moveListCur[stackIdx]];
            int mover = isDefender ? p : opp;
            if (!would_be_legal(mover, move)) {
                returnValue = isDefender;
                returnedFromDeeper = false;
                continue;
            }

            records[stackIdx] = playRecordedUnsafe(mover, move);
            ++stackIdx;
            moveListCur[stackIdx] = -1;
            moveLists[stackIdx].clear();
        }
    }

    int searchIsLadderCapturedAttackerFirst2Libs(int loc, int workingMovesOut[2]) {
        if (!is_on_board(loc)) return 0;
        if (board[loc] != BLACK && board[loc] != WHITE) return 0;
        if (group_liberty_count[group_head[loc]] != 2) return 0;

        int p = board[loc];
        int opp = get_opp(p);
        std::vector<int> moves;
        moves.reserve(2);
        findLiberties(loc, moves);
        if (moves.size() != 2) return 0;

        int m0 = moves[0], m1 = moves[1];
        bool w0 = false, w1 = false;
        if (would_be_legal(opp, m0)) {
            UndoRecord rec = playRecordedUnsafe(opp, m0);
            w0 = searchIsLadderCaptured(loc, true);
            undo(rec);
        }
        if (would_be_legal(opp, m1)) {
            UndoRecord rec = playRecordedUnsafe(opp, m1);
            w1 = searchIsLadderCaptured(loc, true);
            undo(rec);
        }
        int cnt = 0;
        if (w0) workingMovesOut[cnt++] = m0;
        if (w1) workingMovesOut[cnt++] = m1;
        return cnt;
    }

    void calculateAreaForPla(int p, bool safeBigTerritories, bool unsafeBigTerritories,
                             bool isMultiStoneSuicideLegal, int8_t result[ARRSIZE]) const {
        int opp = get_opp(p);
        int16_t regionHeadByLoc[ARRSIZE];
        int16_t nextEmptyOrOpp[ARRSIZE];
        bool bordersNonPassAlivePlaByHead[ARRSIZE];
        std::memset(regionHeadByLoc, 0, sizeof(regionHeadByLoc));
        std::memset(nextEmptyOrOpp, 0, sizeof(nextEmptyOrOpp));
        std::memset(bordersNonPassAlivePlaByHead, 0, sizeof(bordersNonPassAlivePlaByHead));

        constexpr int maxRegions = (XSIZE * YSIZE + 1) / 2 + 1;
        constexpr int vitalMaxLen = maxRegions * 4;
        int16_t vitalForPlaHeadsLists[vitalMaxLen];
        int vitalTotal = 0;

        int numRegions = 0;
        int16_t regionHeads[maxRegions];
        int16_t vitalStart[maxRegions];
        int16_t vitalLen[maxRegions];
        int8_t numInternalSpacesMax2[maxRegions];
        bool containsOpp[maxRegions];

        auto isAdjacentToPlaHead = [&](int loc, int plaHead) -> bool {
            for (int i = 0; i < 4; ++i) {
                int adj = loc + ADJ[i];
                if (board[adj] == p && group_head[adj] == plaHead) return true;
            }
            return false;
        };

        auto buildRegion = [&](auto& self, int head, int tailTarget, int loc, int regionIdx) -> int {
            if (regionHeadByLoc[loc] != PASS_LOC) return tailTarget;
            regionHeadByLoc[loc] = head;

            if (isMultiStoneSuicideLegal || board[loc] == EMPTY) {
                int vStart = vitalStart[regionIdx];
                int oldVLen = vitalLen[regionIdx];
                int newVLen = 0;
                for (int i = 0; i < oldVLen; ++i) {
                    if (isAdjacentToPlaHead(loc, vitalForPlaHeadsLists[vStart + i])) {
                        vitalForPlaHeadsLists[vStart + newVLen] = vitalForPlaHeadsLists[vStart + i];
                        ++newVLen;
                    }
                }
                vitalLen[regionIdx] = newVLen;
            }

            if (numInternalSpacesMax2[regionIdx] < 2) {
                bool isInternal = true;
                for (int i = 0; i < 4; ++i) {
                    if (board[loc + ADJ[i]] == p) { isInternal = false; break; }
                }
                if (isInternal) numInternalSpacesMax2[regionIdx] += 1;
            }

            if (board[loc] == opp) containsOpp[regionIdx] = true;

            nextEmptyOrOpp[loc] = tailTarget;
            int nextTailTarget = loc;
            for (int i = 0; i < 4; ++i) {
                int adj = loc + ADJ[i];
                if (board[adj] == EMPTY || board[adj] == opp) {
                    nextTailTarget = self(self, head, nextTailTarget, adj, regionIdx);
                }
            }
            return nextTailTarget;
        };

        bool atLeastOnePla = false;
        for (int y = 0; y < YSIZE; ++y) {
            for (int x = 0; x < XSIZE; ++x) {
                int loc = make_loc(x, y);
                if (regionHeadByLoc[loc] != PASS_LOC) continue;
                if (board[loc] != EMPTY) {
                    atLeastOnePla |= (board[loc] == p);
                    continue;
                }
                int regionIdx = numRegions++;
                int head = loc;
                regionHeads[regionIdx] = head;
                vitalStart[regionIdx] = vitalTotal;
                numInternalSpacesMax2[regionIdx] = 0;
                containsOpp[regionIdx] = false;

                int vStart = vitalStart[regionIdx];
                int initialVLen = 0;
                for (int i = 0; i < 4; ++i) {
                    int adj = loc + ADJ[i];
                    if (board[adj] == p) {
                        int plaHead = group_head[adj];
                        bool already = false;
                        for (int j = 0; j < initialVLen; ++j) {
                            if (vitalForPlaHeadsLists[vStart + j] == plaHead) { already = true; break; }
                        }
                        if (!already) {
                            vitalForPlaHeadsLists[vStart + initialVLen] = plaHead;
                            ++initialVLen;
                        }
                    }
                }
                vitalLen[regionIdx] = initialVLen;
                int tailTarget = buildRegion(buildRegion, head, head, loc, regionIdx);
                nextEmptyOrOpp[head] = tailTarget;
                vitalTotal += vitalLen[regionIdx];
            }
        }

        // Accumulate unique player heads
        bool headSeen[ARRSIZE];
        std::memset(headSeen, 0, sizeof(headSeen));
        int16_t allPlaHeads[ARRSIZE];
        int numPlaHeads = 0;
        for (int y = 0; y < YSIZE; ++y) {
            for (int x = 0; x < XSIZE; ++x) {
                int loc = make_loc(x, y);
                if (board[loc] == p) {
                    int h = group_head[loc];
                    if (!headSeen[h]) {
                        headSeen[h] = true;
                        allPlaHeads[numPlaHeads++] = h;
                    }
                }
            }
        }

        bool plaHasBeenKilled[ARRSIZE];
        std::memset(plaHasBeenKilled, 0, numPlaHeads * sizeof(bool));
        int16_t vitalCountByPlaHead[ARRSIZE];

        while (true) {
            for (int i = 0; i < numPlaHeads; ++i) vitalCountByPlaHead[allPlaHeads[i]] = 0;
            for (int i = 0; i < numRegions; ++i) {
                int head = regionHeads[i];
                if (bordersNonPassAlivePlaByHead[head]) continue;
                int vStart = vitalStart[i];
                int vLen = vitalLen[i];
                for (int j = 0; j < vLen; ++j) {
                    vitalCountByPlaHead[vitalForPlaHeadsLists[vStart + j]] += 1;
                }
            }

            bool killedAnything = false;
            for (int i = 0; i < numPlaHeads; ++i) {
                if (plaHasBeenKilled[i]) continue;
                int plaHead = allPlaHeads[i];
                if (vitalCountByPlaHead[plaHead] < 2) {
                    plaHasBeenKilled[i] = true;
                    killedAnything = true;
                    int cur = plaHead;
                    while (true) {
                        for (int j = 0; j < 4; ++j) {
                            int adj = cur + ADJ[j];
                            if (board[adj] == EMPTY || board[adj] == opp) {
                                bordersNonPassAlivePlaByHead[regionHeadByLoc[adj]] = true;
                            }
                        }
                        cur = group_next[cur];
                        if (cur == plaHead) break;
                    }
                }
            }
            if (!killedAnything) break;
        }

        for (int i = 0; i < numPlaHeads; ++i) {
            if (!plaHasBeenKilled[i]) {
                int plaHead = allPlaHeads[i];
                int cur = plaHead;
                while (true) {
                    result[cur] = p;
                    cur = group_next[cur];
                    if (cur == plaHead) break;
                }
            }
        }

        for (int i = 0; i < numRegions; ++i) {
            int head = regionHeads[i];
            bool shouldMark = (numInternalSpacesMax2[i] <= 1 && atLeastOnePla && !bordersNonPassAlivePlaByHead[head]) ||
                              (safeBigTerritories && atLeastOnePla && !containsOpp[i] && !bordersNonPassAlivePlaByHead[head]) ||
                              (unsafeBigTerritories && atLeastOnePla && !containsOpp[i]);
            if (shouldMark) {
                int cur = head;
                while (true) {
                    result[cur] = p;
                    cur = nextEmptyOrOpp[cur];
                    if (cur == head) break;
                }
            }
        }
    }

    void calculateAreaChinese(int8_t result[ARRSIZE]) const {
        std::memset(result, 0, ARRSIZE);
        calculateAreaForPla(BLACK, true, true, false, result);
        calculateAreaForPla(WHITE, true, true, false, result);
        for (int y = 0; y < YSIZE; ++y) {
            for (int x = 0; x < XSIZE; ++x) {
                int loc = make_loc(x, y);
                if (result[loc] == EMPTY) result[loc] = board[loc];
            }
        }
    }
};

template <typename Callback>
void iterLadders(const Board& src, Callback&& cb) {
    int8_t solved[ARRSIZE];  // 0 = unsolved, 1 = not laddered, 2 = laddered
    std::memset(solved, 0, sizeof(solved));
    Board copy = src;
    int emptyWork[2];

    for (int y = 0; y < YSIZE; ++y) {
        for (int x = 0; x < XSIZE; ++x) {
            int pos = y * 19 + x;
            int loc = make_loc(x, y);
            int stone = src.board[loc];
            if (stone == BLACK || stone == WHITE) {
                int libs = src.num_liberties(loc);
                if (libs == 1 || libs == 2) {
                    int head = src.group_head[loc];
                    if (solved[head] != 0) {
                        if (solved[head] == 2) cb(loc, pos, emptyWork, 0);
                    } else {
                        int wm[2];
                        int nwm = 0;
                        bool laddered = false;
                        if (libs == 1) {
                            laddered = copy.searchIsLadderCaptured(loc, true);
                        } else {
                            nwm = copy.searchIsLadderCapturedAttackerFirst2Libs(loc, wm);
                            laddered = (nwm > 0);
                        }
                        solved[head] = laddered ? 2 : 1;
                        if (laddered) cb(loc, pos, wm, nwm);
                    }
                }
            }
        }
    }
}

void fill_row_features_chinese(
    const Board& board,
    const Board& prevBoard,
    const Board& prevPrevBoard,
    int pla,
    const int* played_pla,
    const int* played_loc,
    int move_idx,
    uint8_t* bin_out,   // [22][361] NCHW for this slot
    float* glob_out     // [19]
) {
    int opp = get_opp(pla);
    std::memset(bin_out, 0, 22 * 361);
    std::memset(glob_out, 0, 19 * sizeof(float));

    auto set_bin = [&](int ch, int pos) { bin_out[ch * 361 + pos] = 1; };

    for (int y = 0; y < YSIZE; ++y) {
        for (int x = 0; x < XSIZE; ++x) {
            int pos = y * 19 + x;
            set_bin(0, pos);
            int loc = make_loc(x, y);
            int stone = board.board[loc];
            if (stone == pla) {
                set_bin(1, pos);
            } else if (stone == opp) {
                set_bin(2, pos);
            }
            if (stone == pla || stone == opp) {
                int libs = board.num_liberties(loc);
                if (libs == 1) set_bin(3, pos);
                else if (libs == 2) set_bin(4, pos);
                else if (libs == 3) set_bin(5, pos);
            }
        }
    }

    if (board.simple_ko_point != -1) {
        set_bin(6, loc_to_tensor_pos(board.simple_ko_point));
    }

    if (move_idx >= 1 && played_pla[move_idx - 1] == opp) {
        int l1 = played_loc[move_idx - 1];
        if (l1 != PASS_LOC) set_bin(9, loc_to_tensor_pos(l1));
        else glob_out[0] = 1.0f;

        if (move_idx >= 2 && played_pla[move_idx - 2] == pla) {
            int l2 = played_loc[move_idx - 2];
            if (l2 != PASS_LOC) set_bin(10, loc_to_tensor_pos(l2));
            else glob_out[1] = 1.0f;

            if (move_idx >= 3 && played_pla[move_idx - 3] == opp) {
                int l3 = played_loc[move_idx - 3];
                if (l3 != PASS_LOC) set_bin(11, loc_to_tensor_pos(l3));
                else glob_out[2] = 1.0f;

                if (move_idx >= 4 && played_pla[move_idx - 4] == pla) {
                    int l4 = played_loc[move_idx - 4];
                    if (l4 != PASS_LOC) set_bin(12, loc_to_tensor_pos(l4));
                    else glob_out[3] = 1.0f;

                    if (move_idx >= 5 && played_pla[move_idx - 5] == opp) {
                        int l5 = played_loc[move_idx - 5];
                        if (l5 != PASS_LOC) set_bin(13, loc_to_tensor_pos(l5));
                        else glob_out[4] = 1.0f;
                    }
                }
            }
        }
    }

    iterLadders(board, [&](int loc, int pos, const int* wm, int nwm) {
        set_bin(14, pos);
        if (board.board[loc] == opp && board.num_liberties(loc) > 1) {
            for (int i = 0; i < nwm; ++i) {
                set_bin(17, loc_to_tensor_pos(wm[i]));
            }
        }
    });

    iterLadders(prevBoard, [&](int /*loc*/, int pos, const int* /*wm*/, int /*nwm*/) {
        set_bin(15, pos);
    });

    iterLadders(prevPrevBoard, [&](int /*loc*/, int pos, const int* /*wm*/, int /*nwm*/) {
        set_bin(16, pos);
    });

    int8_t area[ARRSIZE];
    board.calculateAreaChinese(area);
    for (int y = 0; y < YSIZE; ++y) {
        for (int x = 0; x < XSIZE; ++x) {
            int loc = make_loc(x, y);
            int pos = y * 19 + x;
            if (area[loc] == pla) set_bin(18, pos);
            else if (area[loc] == opp) set_bin(19, pos);
        }
    }

    // Global features for RULES_CHINESE (whiteKomi=7.5, 19x19)
    float selfKomi = (pla == WHITE) ? 7.5f : -7.5f;
    glob_out[5] = selfKomi / 20.0f;
    double komiFloor = std::floor((static_cast<double>(selfKomi) - 1.0) / 2.0) * 2.0 + 1.0;
    double delta = static_cast<double>(selfKomi) - komiFloor;
    if (delta < 0.0) delta = 0.0;
    if (delta > 2.0) delta = 2.0;
    double wave = (delta < 0.5) ? delta : ((delta < 1.5) ? (1.0 - delta) : (delta - 2.0));
    glob_out[18] = static_cast<float>(wave);
}

}  // namespace

extern "C" {

// Replay one game and fill features for all selected plies.
// Inputs:
//   colours[num_moves] : 0 for BLACK, 1 for WHITE
//   xs[num_moves], ys[num_moves] : 0..18, or -1 for pass
//   selected_indices[num_selected] : sorted ascending ply indices (>= 8)
// Outputs:
//   bin_out[num_selected * 22 * 361] : uint8 NCHW binary features
//   glob_out[num_selected * 19]      : float32 global features
//   pos_out[num_selected]            : int64 target move tensor positions
// Returns 0 on success, -1 on illegal move error.
int replay_game_cpp(
    const int32_t* colours,
    const int32_t* xs,
    const int32_t* ys,
    int num_moves,
    const int32_t* selected_indices,
    int num_selected,
    uint8_t* bin_out,
    float* glob_out,
    int64_t* pos_out
) {
    if (num_selected <= 0) return -2;
    int max_sel = selected_indices[num_selected - 1];
    if (max_sel >= num_moves) return -3;

    Board cur_board;
    cur_board.init_empty();
    Board prev1_board = cur_board;
    Board prev2_board = cur_board;

    std::vector<int> played_pla(max_sel + 1);
    std::vector<int> played_loc(max_sel + 1);

    int sel_ptr = 0;
    for (int index = 0; index <= max_sel; ++index) {
        int player = (colours[index] == 0) ? BLACK : WHITE;
        cur_board.pla = player;
        int location = (xs[index] < 0) ? PASS_LOC : make_loc(xs[index], ys[index]);

        if (sel_ptr < num_selected && index == selected_indices[sel_ptr]) {
            const Board& pb = (index > 0) ? prev1_board : cur_board;
            const Board& ppb = (index > 1) ? prev2_board : pb;
            fill_row_features_chinese(
                cur_board, pb, ppb, player,
                played_pla.data(), played_loc.data(), index,
                bin_out + static_cast<size_t>(sel_ptr) * 22 * 361,
                glob_out + static_cast<size_t>(sel_ptr) * 19
            );
            pos_out[sel_ptr] = loc_to_tensor_pos(location);
            ++sel_ptr;
        }

        prev2_board = prev1_board;
        prev1_board = cur_board;
        if (!cur_board.play(player, location)) {
            return -1;
        }
        played_pla[index] = player;
        played_loc[index] = location;
    }
    return 0;
}

}  // extern "C"
