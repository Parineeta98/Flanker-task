import matplotlib.pyplot as plt
import numpy as np
import random 
import time
import csv
import os
import sys
from datetime import datetime
import interactive_figure 
import flanker
from PyQt5.QtWidgets import QApplication, QInputDialog

def main():
    """the main function to run practice trials, the main Flanker task, and data collection"""
    participant_number = get_participant_number() #to get participant IDs
    if participant_number is None: # dialog cancelled: stop before anything is shown
        sys.exit('No participant number entered, experiment not started.')
    interactive_figure.create()
    interactive_figure.fullscreen()
    practice_loop() #to run practice trials
    run_experiment(participant_number) #to run main experiment
    end_text = "Great! \n You have finished the Flanker task!"
    show_feedback(end_text) #to mark end of experiment
    interactive_figure.close()

def get_participant_number():
    '''to create participant IDs'''
    app = QApplication([])
    participant_number, ok = QInputDialog.getInt(None, "Input", "Enter participant number:")
    app.quit()
    return participant_number if ok else None

def rand_target():
    '''randomize the input of flanker target'''
    given_target = ['tri','sq']
    random_target = random.choice(given_target)
    return random_target

def rand_condition():
    '''randomize the flanker condition'''
    given_conditions = ['con','incon','neu']
    random_condition = random.choice(given_conditions)
    return random_condition

# for practice trials' flanker input, to make sure that every combination is presented twice
def check_practice_counter(target,condition,practice_counters):
    '''this function is to check if the counter for specific target-type combination has reached 2 in practice tests,
    input: 
    target and condition are randomly chosen according to rand_ functions,
    practice_counters is the list of counters for each combination during practice '''
    target_index = ['tri','sq'].index(target)
    type_index = ['con', 'incon', 'neu'].index(condition)
    #The .index(): find the index of the first occurrence of a value in a list. 
    if practice_counters[target_index, type_index] < 2: #if this combination has not yet appeared twice
        return True # Combination is valid and can be presented
    else:
        return False # Combination has reached the limit, skip it
    
# for flanker's input generation, to make sure every task-symbol combination is shown 20 times
def check_counter(target,condition,counters):
    '''this function is to check if the counter for specific target-type combination has reached 20 in flanker task,
    and then to stop generating this combination after 20 trials
    input: 
    target and condition are randomly chosen by according rand_ functions thus no input checks added here,
    counters is the list of counters for each combination (2X3) during the actual task '''
    target_index = ['tri','sq'].index(target)
    type_index = ['con', 'incon', 'neu'].index(condition)
    #The .index(): find the index of the first occurrence of a value in a list. 
    if counters[target_index, type_index] < 20: #if this combination has not yet received 20 valid responses
        return True # Combination is valid and can be presented
    else:
        return False # Combination has reached the limit, skip it

def show_feedback(feedback_text):
    '''this function is to present a feedback text (string) depending on the context and subject's response'''
    interactive_figure.clear()
    plt.xlim(35,65)
    plt.ylim(49,51)
    plt.xticks([])
    plt.yticks([]) 
    plt.text(50, 50, feedback_text, ha='center', va='center', fontsize = 24)
    interactive_figure.draw()
    interactive_figure.wait_for_interaction()

def show_interval():
    '''this function is to present a blank screen interval between trials'''
    interactive_figure.clear()
    plt.xlim(35,65)
    plt.ylim(49,51)
    plt.xticks([])
    plt.yticks([]) 
    interactive_figure.draw()
    interactive_figure.wait(interval=1)

def is_valid_keypress(key):
    '''this is a input-check function to make sure the key press is only what we asked for: a and l'''
    if key in {'a','l'}:
        return True
    else:
        return False 

def is_correct(target, key):
    """Checks whether the pressed key corresponds to the stimulus:
    'a' for target triangle, 'l' for target square
    inputs are actually being checked in this function"""
    if (target == 'tri' and key == 'a') or (target == 'sq' and key == 'l'):
        return True
    else:
        return False

# saving data: one row is appended to the CSV right after every trial and forced to disk,
# so a crash or a closed window loses at most the trial that was running
DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
CSV_HEADER = ["participant_number", "trial_number", "block", "target", "type", "key", "reaction_time", "accuracy"]

def create_data_file(participant_num):
    """Creates data/flanker_participant_<n>.csv with a header and returns its path.
    If that file already exists (e.g. a restarted session) a timestamp is added, so old data are never overwritten."""
    os.makedirs(DATA_DIR, exist_ok=True)
    filename = os.path.join(DATA_DIR, f"flanker_participant_{participant_num}.csv")
    if os.path.exists(filename):
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = os.path.join(DATA_DIR, f"flanker_participant_{participant_num}_{stamp}.csv")
    with open(filename, "w", newline="") as f:
        csv.writer(f).writerow(CSV_HEADER)
    return filename

def save_trial(filename, row):
    """Appends one trial (a list in CSV_HEADER order) to the data file and flushes it to disk."""
    with open(filename, "a", newline="") as f:
        csv.writer(f).writerow(row)
        f.flush()
        os.fsync(f.fileno())

def practice_trials():
    '''a demo of one practice program, runs 12 trials in total
    output the number of correct trials out of the 12 trials'''
    # create the layout
    interactive_figure.clear()
    plt.xlim(35,65)
    plt.ylim(49,51)
    plt.xticks([])
    plt.yticks([]) 

    # welcome texts
    welcome_text = 'Thank you for taking the Flanker task! \n \n Before starting: \n Position yourself at arms length from the monitor \n and try to maintain this viewing distance throughout the experiment \n \n Press any key to start practice trials.' 
    show_feedback(welcome_text)

    # show instructions
    instruction_text = "The objective of the Flanker task is to focus on \n the shape displayed in the middle of the screen. \n \n A black cross is presented before each trial for fixation, \n please stare at the center of the screen throughout the task.\n \n If the shape is a triangle, press key 'A'. \n If the shape is a square, press key 'L'. \n \n You will now do some practice trials to get familiar with the task!\n Press any key to continue."
    show_feedback(instruction_text)

    # ready to start practice
    start_practice_text = "Practice trials start! \n Press any key to continue."
    show_feedback(start_practice_text)
    interactive_figure.clear()

    # start practice trials
    # a small counters' list for practice: we decide to show each combination twice, so 12 trials in total (the condition to pass practice is to have 9 correct trials out of 12 total trials, see in practice_loop)
    practice_trial_num=0
    practice_counters = np.zeros((2,3),dtype=int)
    correct_num = 0

    while practice_trial_num < 12: # when not all trials are done, repeat the loop
        
        # randomize the stimuli type
        target = rand_target()
        condition = rand_condition()

        # if show all combinations twice, end of practice
        if all(counter == 2 for counter in practice_counters.flatten()):
            break

        # if haven't shown all combinations twice, keep on presenting, increment in the counter and total trial number
        if check_practice_counter(target, condition, practice_counters):
            target_index = ['tri', 'sq'].index(target)
            type_index = ['con', 'incon', 'neu'].index(condition)
            practice_counters[target_index, type_index] += 1
            practice_trial_num += 1

            # show fixation for 0.5s
            flanker.showfixation()

            # show flanker stimulus for 2.5s
            flanker.flanker(target, condition)
            interactive_figure.wait_for_interaction(interval=2.5)
            last_keypress = interactive_figure.last_keypress
            # show blank screen for 1s
            show_interval()

            # only add 1 when the response in made within 2.5s and response correct
            if is_correct(target, last_keypress):
                correct_num += 1
            # otherwise the correct_num stays the same
            else:
               correct_num += 0
            interactive_figure.clear()
        else:
            continue
    return correct_num

def practice_loop():
    '''this is a loop of practice trials, with the condition of 75% accuracy to stop the loop'''
    correct_trial_num= practice_trials()
    while correct_trial_num < 9:
        #accuracy too low: show negative feedback, try again
        negative_feedback_text = "Sorry! Maybe you did not understand the instructions.\n Let’s go back to the start again.\n This time please read the instructions carefully. \n Make sure you understand what you’re asked to do in this task. \n Don’t be defeated! This is just a practice. Let’s try again!"
        show_feedback(negative_feedback_text)
        # repeat the practice
        correct_trial_num = practice_trials()
    #pass the practice test: show good job 
    positive_feedback_text1 = "Great! You got it right! \n  \n When the target was triangle, the correct response was: A. \n When the target was square, the correct response was: L."
    show_feedback(positive_feedback_text1)
    #show end of practice
    positive_feedback_text2 = "End of practice! \n Start the task when you're ready. "
    show_feedback(positive_feedback_text2)
    interactive_figure.clear()
            
def run_experiment(participant_number):
    """Run our experiment."""
    """this is the actual flanker task program: to present the stimuli multiple times throughout the test
    until the 'end condition' is met: 20 trials for all target + type combinations
    meanwhile collect data for each trial, and store them in a csv file
    input: participant number (int)
    output: a whole data file containing all info from each trial in the task:
    participant #, trial #, target type, condition type, reaction time, accuracy"""

    # trial_number counts every presented trial and never resets (needed for trial-order analyses);
    # trials_since_break is reset at each break; block is 1, 2, 3, ... (a new block starts after each break)
    trial_number = 0
    trials_since_break = 0
    block = 1

    # counters for trials of different combinations (limit is 20):
    # Initialize counters for each combination of target and type
    # Using a 2D list to represent counters
    # Each row corresponds to a target, and each column corresponds to a type
    # updated after trials and checked by a 'check_counter' function to exclude 20-trial combination
    counters = np.zeros((2,3),dtype=int)

    # Create the layout for this figure.
    plt.xlim(35,65)
    plt.ylim(49,51)
    plt.xticks([])
    plt.yticks([]) 

    # Display the starting text at the center of the figure
    start_text = "Press any key to start the task!"
    show_feedback(start_text)

    # Clear the figure.
    interactive_figure.clear()

    # Create the data file now, so every trial can be written as soon as it ends
    data_file = create_data_file(participant_number)

    # Main loop for the experiment
    while True: # repeat until every target x condition combination has 20 valid responses (break every 60 trials)
        # randomize the stimulus type
        target = rand_target()
        condition = rand_condition()

        # if show all combinations are shown 20 times -> end of task
        if all(counter == 20 for counter in counters.flatten()):
            break

        if check_counter(target, condition, counters): # if not 20 for each counter yet, keep showing stimulus -> continue experiment

            # part1: present stimulus
            # show fixation for 0.5s
            flanker.showfixation()

            # show flanker stimulus for 2.5s, record time and key
            flanker.flanker(target, condition)
            interactive_figure.draw() # draw the stimulus first, then start the clock (see README: timing limits)
            start_time = time.perf_counter() # high-resolution clock, not affected by system clock changes
            interactive_figure.wait_for_interaction(interval=2.5)
            end_time = time.perf_counter()
            last_keypress = interactive_figure.last_keypress

            # show blank screen interval for 1s
            show_interval()

            # part2: counter increment, record and store data
            # if response is made within the limit of 2.5s
            if last_keypress is not None:
                #record the RT
                reaction_time = end_time - start_time
                
                # if the keypress is invalid, not 'A' or 'L', this trial does not count
                if not is_valid_keypress(last_keypress):
                    reaction_time = -1
                    correctness = -1
                
                # if the keypress is valid, increment in the according counter
                else:
                    if is_correct(target, last_keypress):
                        target_index = ['tri', 'sq'].index(target)
                        type_index = ['con', 'incon', 'neu'].index(condition)
                        counters[target_index, type_index] += 1
                        correctness = 1
                    else:
                        target_index = ['tri', 'sq'].index(target)
                        type_index = ['con', 'incon', 'neu'].index(condition)
                        counters[target_index, type_index] += 1
                        correctness = 0
            
            # if no response is made within 2.5s, do not count this trial
            else:
               # The case where the timeout occurred
               reaction_time = -1
               correctness = -1
            
            interactive_figure.clear()
            trial_number += 1
            trials_since_break += 1

            # write this trial to the data file straight away
            # (target is recorded once per trial; previously it was appended twice, which shifted the target column)
            save_trial(data_file, [participant_number, trial_number, block, target, condition,
                                   last_keypress if last_keypress is not None else "", reaction_time, correctness])

            # every 60 trials, take a break (unless the task is already finished)
            if trials_since_break == 60 and not all(counter == 20 for counter in counters.flatten()):
               # show break text
               rest_text = "Brilliant! 60 Trials are done!\n Take a rest as long as you want. \n When you're ready, press any key to continue the test."
               show_feedback(rest_text)
               trials_since_break = 0
               block += 1
            interactive_figure.clear()

        else:
          continue

if __name__ == "__main__":
    main()

