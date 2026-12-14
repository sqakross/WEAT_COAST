CREATE TABLE wccr_terminal_slot_id_v2 (
    terminal_id INTEGER NOT NULL
        REFERENCES wccr_terminals_v1(id),
    user_id INTEGER NOT NULL
        REFERENCES "user"(id),
    finger_slot INTEGER NOT NULL
        CHECK(finger_slot IN (1,2)),
    fingerprint_id INTEGER NOT NULL
        CHECK(fingerprint_id BETWEEN 1 AND 65534),
    PRIMARY KEY(terminal_id,user_id,finger_slot),
    UNIQUE(terminal_id,fingerprint_id)
);
