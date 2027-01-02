`Index1Session::end` and `SellaSaddleSession::end` return a `SearchEnd`, which
says what is known of the point where a saddle search stands.
`with_end_check` and `set_end_check` set the most force calls and the
displacement of the check, and `None` turns it off.
ABI minor 90 adds `RGSADDLE_STATUS_NO_SADDLE`, `rgsaddle_index1_end`,
`rgsaddle_sella_saddle_end`, `rgsaddle_index1_set_end_check` and
`rgsaddle_sella_saddle_set_end_check`.
Python has `rgsaddle.SearchEnd`, `rgsaddle.ase.Sella.end` and the argument
`end_check`.
