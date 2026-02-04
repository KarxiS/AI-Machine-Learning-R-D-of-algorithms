/*
* Name           : search_solver.cc
* Project        : SUI-3
* Description    : Implementation of search algorithms
*
* Author         : xsugar00
*/
#include "search-strategies.h"
#include "memusage.h"
#include <queue>
#include <stack>
#include <set>
#include <map>
#include <algorithm>

std::vector<SearchAction> BreadthFirstSearch::solve(const SearchState &init_state) {
    /* create new */
    std::queue<SearchState> states;
    std::queue<std::vector<SearchAction>> actionQue;
    std::set<SearchState> visited; //visited set

    /* push init state */
    visited.insert(init_state); // visited nastavime (mark as visited)
    states.push(init_state);
    actionQue.push({});

    /* expand until done */
    while (!states.empty()) {
        size_t memoryUsage = getCurrentRSS(); 
		/* 50MB = 1024 * 1024 * 50 */
        size_t memoryLimit = mem_limit_ - 50 * 1024 * 1024;

        /* if memory limit is hit, return empty */
        if (memoryUsage > memoryLimit) {
            return {};
        }

        /* get current state */
        SearchState currentState = states.front();
        std::vector<SearchAction> currentActions = actionQue.front();
        states.pop();
        actionQue.pop();

        /* check the state is final, return solution */
        if (currentState.isFinal()) {
            return currentActions;
        }

        /* else get expanded actions from current state */
        auto actions = currentState.actions();

        /* expand each */
        for (const auto &action : actions) {
            /* move for each state */
            SearchState nextState = action.execute(currentState);

            // ak bol navstiveny.. (if it was visited..)
            if (visited.find(nextState) == visited.end()) {
                visited.insert(nextState); // set nacvstiveny (set as visited)
                std::vector<SearchAction> nextActions = currentActions;

                nextActions.push_back(action);
                states.push(nextState);
                actionQue.push(nextActions);

            }
        }
    }

    /* if there is no solution, return empty */
    return {};
}

std::vector<SearchAction> DepthFirstSearch::solve(const SearchState &init_state) {
    /* create new */
    std::stack<std::pair<SearchState, int>> states;
    std::stack<std::vector<SearchAction>> actionStack;

    /* push init state */
    states.push({init_state, 0});
    actionStack.push({});

    /* expand until done */
    while (!states.empty()) {
        size_t memoryUsage = getCurrentRSS(); 
        /* 50MB = 1024 * 1024 * 50 */
        size_t memoryLimit = mem_limit_ - 50 * 1024 * 1024;

        /* if memory limit is hit, return empty */
        if (memoryUsage > memoryLimit) {
            return {};
        }

        /* get current state */
        SearchState currentState = states.top().first;
        int currentDepth = states.top().second;
        std::vector<SearchAction> currentActions = actionStack.top();
        states.pop();
        actionStack.pop();

        /* check the state is final, return solution */
        if (currentState.isFinal()) {
            return currentActions;
        }

        /* if current depth exceeds the depth limit, skip expanding this state */
        if (currentDepth >= depth_limit_) {
            continue;
        }

        /* else get expanded actions from current state */
        auto actions = currentState.actions();

        /* expand each */
        for (const auto &action : actions) {
            /* move for each state */
            SearchState nextState = action.execute(currentState);
            std::vector<SearchAction> nextActions = currentActions;

            nextActions.push_back(action);
            states.push({nextState, currentDepth + 1});
            actionStack.push(nextActions);
        }
    }

    /* if there is no solution, return empty */
    return {};
}

std::vector<SearchAction> AStarSearch::solve(const SearchState &init_state) {
    /* init */
    std::priority_queue<std::pair<double, SearchState>, std::vector<std::pair<double, SearchState>>, std::greater<>> frontier;
    std::map<SearchState, std::vector<SearchAction>> came_from;
    std::map<SearchState, double> score;
    
    frontier.push({0.0, init_state});
    score[init_state] = 0.0;

    while (!frontier.empty()) {
        size_t memoryUsage = getCurrentRSS(); 
        size_t memoryLimit = mem_limit_ - 50 * 1024 * 1024;

        /* if memory limit is hit, return empty */
        if (memoryUsage > memoryLimit) {
            return {};
        }

        /* get current cost */
        SearchState currentState = frontier.top().second;
        frontier.pop();

        /* check the state is final, return solution */
        if (currentState.isFinal()) {
            return came_from[currentState];
        }

        /* expand each */
        for (const auto &action : currentState.actions()) {
            SearchState nextState = action.execute(currentState);
            double currentScore = score[currentState] + 1.0f;

            /* move for the best state */
            if (score.find(nextState) == score.end() || currentScore < score[nextState]) {
                score[nextState] = currentScore;
                double cost = compute_heuristic(nextState, *heuristic_);
                frontier.push({currentScore + cost, nextState});

                std::vector<SearchAction> actionNextState = came_from[currentState];
                actionNextState.push_back(action);
                came_from[nextState] = actionNextState;
            }
        }
    }

    /* if there is no solution, return empty */
    return {};
}


/* ignore */
double StudentHeuristic::distanceLowerBound(const GameState &state) const {
    return 0;
}