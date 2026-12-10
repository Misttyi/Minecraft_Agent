"""Additional real boundary-frame cards; all other review records stay intact."""
from evidence.agent2.phase0.review import main

CASES = [
    ('return_table_train_3131', 'evidence/agent2/replays/tools_3131.npz',
     [68, 69, 73, 74, 88, 89, 100, 101, 107, 108, 109, 110]),
    ('return_table_validation_3132', 'evidence/agent2/replays/tools_3132.npz',
     [19, 20, 36, 37, 43, 44, 45, 46, 51, 52, 53, 54]),
    ('air_recovery_train_3120', 'evidence/agent2/transfer/raw/survive_day_3120_water.npz',
     [6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 20, 21]),
]

if __name__ == '__main__':
    main(CASES, 'priority_review_cases.jsonl')
