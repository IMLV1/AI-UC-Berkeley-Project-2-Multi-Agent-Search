# multiAgents.py
# --------------
# Licensing Information:  You are free to use or extend these projects for
# educational purposes provided that (1) you do not distribute or publish
# solutions, (2) you retain this notice, and (3) you provide clear
# attribution to UC Berkeley, including a link to http://ai.berkeley.edu.
# 
# Attribution Information: The Pacman AI projects were developed at UC Berkeley.
# The core projects and autograders were primarily created by John DeNero
# (denero@cs.berkeley.edu) and Dan Klein (klein@cs.berkeley.edu).
# Student side autograding was added by Brad Miller, Nick Hay, and
# Pieter Abbeel (pabbeel@cs.berkeley.edu).


from util import manhattanDistance
from game import Directions
import random, util

from game import Agent
from pacman import GameState

class ReflexAgent(Agent):
    """
    A reflex agent chooses an action at each choice point by examining
    its alternatives via a state evaluation function.

    The code below is provided as a guide.  You are welcome to change
    it in any way you see fit, so long as you don't touch our method
    headers.
    """


    def getAction(self, gameState: GameState):
        """
        You do not need to change this method, but you're welcome to.

        getAction chooses among the best options according to the evaluation function.

        Just like in the previous project, getAction takes a GameState and returns
        some Directions.X for some X in the set {NORTH, SOUTH, WEST, EAST, STOP}
        """
        # Collect legal moves and successor states
        legalMoves = gameState.getLegalActions()

        # Choose one of the best actions
        scores = [self.evaluationFunction(gameState, action) for action in legalMoves]
        bestScore = max(scores)
        bestIndices = [index for index in range(len(scores)) if scores[index] == bestScore]
        chosenIndex = random.choice(bestIndices) # Pick randomly among the best

        "Add more of your code here if you want to"

        return legalMoves[chosenIndex]

    def evaluationFunction(self, currentGameState: GameState, action):
        """
        Design a better evaluation function here.

        The evaluation function takes in the current and proposed successor
        GameStates (pacman.py) and returns a number, where higher numbers are better.

        The code below extracts some useful information from the state, like the
        remaining food (newFood) and Pacman position after moving (newPos).
        newScaredTimes holds the number of moves that each ghost will remain
        scared because of Pacman having eaten a power pellet.

        Print out these variables to see what you're getting, then combine them
        to create a masterful evaluation function.
        """
        # Useful information you can extract from a GameState (pacman.py)
        successorGameState = currentGameState.generatePacmanSuccessor(action)
        newPos = successorGameState.getPacmanPosition()
        newFood = successorGameState.getFood()
        newGhostStates = successorGameState.getGhostStates()
        newScaredTimes = [ghostState.scaredTimer for ghostState in newGhostStates]

        "*** YOUR CODE HERE ***"
        score = 0
        
        ghostDistance = [manhattanDistance(newPos, ghost.getPosition()) for ghost in newGhostStates]
        
        foodDistance = [manhattanDistance(newPos, food) for food in newFood.asList()]
        
        for dis in foodDistance:
            if dis < 3:
                score += 2
            elif dis < 6:
                score += 1
            elif dis < 15:
                score += 1 / 2
            else:
                score += 1 / 10
        
        if min(ghostDistance) < 2:
            score -= score / 2
        elif min(ghostDistance) < 5:
            score -= score / 4

        return successorGameState.getScore() + score

def scoreEvaluationFunction(currentGameState: GameState):
    """
    This default evaluation function just returns the score of the state.
    The score is the same one displayed in the Pacman GUI.

    This evaluation function is meant for use with adversarial search agents
    (not reflex agents).
    """
    return currentGameState.getScore()

class MultiAgentSearchAgent(Agent):
    """
    This class provides some common elements to all of your
    multi-agent searchers.  Any methods defined here will be available
    to the MinimaxPacmanAgent, AlphaBetaPacmanAgent & ExpectimaxPacmanAgent.

    You *do not* need to make any changes here, but you can if you want to
    add functionality to all your adversarial search agents.  Please do not
    remove anything, however.

    Note: this is an abstract class: one that should not be instantiated.  It's
    only partially specified, and designed to be extended.  Agent (game.py)
    is another abstract class.
    """

    def __init__(self, evalFn = 'scoreEvaluationFunction', depth = '2'):
        self.index = 0 # Pacman is always agent index 0
        self.evaluationFunction = util.lookup(evalFn, globals())
        self.depth = int(depth)

class MinimaxAgent(MultiAgentSearchAgent):
    """
    Your minimax agent (question 2)
    """

    def getAction(self, gameState: GameState):
        """
        Returns the minimax action from the current gameState using self.depth
        and self.evaluationFunction.

        Here are some method calls that might be useful when implementing minimax.

        gameState.getLegalActions(agentIndex):
        Returns a list of legal actions for an agent
        agentIndex=0 means Pacman, ghosts are >= 1

        gameState.generateSuccessor(agentIndex, action):
        Returns the successor game state after an agent takes an action

        gameState.getNumAgents():
        Returns the total number of agents in the game

        gameState.isWin():
        Returns whether or not the game state is a winning state

        gameState.isLose():
        Returns whether or not the game state is a losing state
        """
        "*** YOUR CODE HERE ***"
        def max_value(state, depth):
            if depth == 0 or state.isWin() or state.isLose():
                return self.evaluationFunction(state)
            v = float("-inf")
            for action in state.getLegalActions(0):
                successor = state.generateSuccessor(0, action)
                v = max(v, min_value(successor, 1, depth))
            return v

        def min_value(state, agentIndex, depth):
            if state.isWin() or state.isLose():
                return self.evaluationFunction(state)
            v = float("inf")
            num_agents = state.getNumAgents()
            for action in state.getLegalActions(agentIndex):
                successor = state.generateSuccessor(agentIndex, action)
                if agentIndex == num_agents - 1:
                    v = min(v, max_value(successor, depth - 1))
                else:
                    v = min(v, min_value(successor, agentIndex + 1, depth))
            return v

        def minimax_value(state):
            best_action = None
            v = float("-inf")
            for action in state.getLegalActions(0):
                successor = state.generateSuccessor(0, action)
                value = min_value(successor, 1, self.depth)
                if value > v:
                    v = value
                    best_action = action
            return best_action

        return minimax_value(gameState)
        util.raiseNotDefined()

class AlphaBetaAgent(MultiAgentSearchAgent):
    """
    Your minimax agent with alpha-beta pruning (question 3)
    """

    def getAction(self, gameState: GameState):
        """
        Returns the minimax action using self.depth and self.evaluationFunction
        """
        "*** YOUR CODE HERE ***"
        def max_value(state, depth, alpha, beta):
            if depth == 0 or state.isWin() or state.isLose():
                return self.evaluationFunction(state)
            v = float('-inf')
            for action in state.getLegalActions(0):
                successor = state.generateSuccessor(0, action)
                v = max(v, min_value(successor, 1, depth, alpha, beta))
                if v > beta:  
                    return v
                alpha = max(alpha, v)
            return v

        def min_value(state, agentIndex, depth, alpha, beta):
            if state.isWin() or state.isLose():
                return self.evaluationFunction(state)
            v = float('inf')
            num_agents = state.getNumAgents()
            for action in state.getLegalActions(agentIndex):
                successor = state.generateSuccessor(agentIndex, action)
                if agentIndex >= num_agents - 1:  
                    v = min(v, max_value(successor, depth - 1, alpha, beta))
                else:  
                    v = min(v, min_value(successor, agentIndex + 1, depth, alpha, beta))
                if v < alpha:  
                    return v
                beta = min(beta, v)
            return v
        
        def alpha_beta(state):
            alpha = float("-inf")
            beta = float("inf")
            best_action = None
            v = float("-inf")

            for action in state.getLegalActions(0):
                prev_v = v
                successor = state.generateSuccessor(0, action)
                v = max(v, min_value(successor, 1, self.depth, alpha, beta))
                if prev_v != v:
                    best_action = action
                if v > beta:
                    return best_action
                alpha = max(alpha, v)
            return best_action

        return alpha_beta(gameState)
        util.raiseNotDefined()

class ExpectimaxAgent(MultiAgentSearchAgent):
    """
      Your expectimax agent (question 4)
    """

    def getAction(self, gameState: GameState):
        """
        Returns the expectimax action using self.depth and self.evaluationFunction

        All ghosts should be modeled as choosing uniformly at random from their
        legal moves.
        """
        "*** YOUR CODE HERE ***"
        def expectimax(state, agentIndex, depth):
            if state.isWin() or state.isLose() or depth == self.depth:
                return self.evaluationFunction(state)
            
            v = float("-inf")
            if agentIndex == 0:
                max_value = float("-inf")
                best_action = None
                for action in state.getLegalActions(agentIndex):
                    successor = state.generateSuccessor(agentIndex, action)
                    val = expectimax(successor, 1, depth)  
                    if val > max_value:
                        max_value = val
                        best_action = action
                if depth == 0:
                    return best_action  
                else:
                    return max_value
            else:
                actions = state.getLegalActions(agentIndex)
                if len(actions) == 0:
                    return self.evaluationFunction(state)
                total = 0
                for action in actions:
                    successor = state.generateSuccessor(agentIndex, action)
                    next_agent = agentIndex + 1
                    next_depth = depth
                    if agentIndex >= state.getNumAgents() - 1:
                        next_agent = 0
                        next_depth += 1
                    total += expectimax(successor, next_agent, next_depth)
                return total / len(actions)
            
        return expectimax(gameState, 0 , 0)    
        util.raiseNotDefined()

def betterEvaluationFunction(currentGameState: GameState):
    """
    Your extreme ghost-hunting, pellet-nabbing, food-gobbling, unstoppable
    evaluation function (question 5).

    DESCRIPTION: <write something here so we know what you did>
    """
    "*** YOUR CODE HERE ***"
    newPos = currentGameState.getPacmanPosition()
    newFood = currentGameState.getFood()
    newGhostStates = currentGameState.getGhostStates()
    
    ghostValue = 10.0   
    foodValue = 10.0
    scaredGhostValue = 50.0
    
    score = 0
    for ghost in newGhostStates:
        distance = manhattanDistance(newPos, ghost.getPosition())

        if distance > 0:
            if ghost.scaredTimer > 0:
                score += scaredGhostValue / distance
            else:
                score -= ghostValue / distance
                
    foodDistance = [manhattanDistance(newPos, food) for food in newFood.asList()]
    
    if len(foodDistance) != 0:
        score += foodValue / min(foodDistance)
        
    return currentGameState.getScore() + score
    util.raiseNotDefined()

# Abbreviation
better = betterEvaluationFunction
