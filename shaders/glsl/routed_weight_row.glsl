// Packed expert tensors store one complete matrix per expert. A zero count
// is the ordinary projection contract, so it does not load any expert ID.
// Q4_K/Q5_K/Q6_K and their cooperative variants compute the row inline.
// Their all-slot dispatch interprets expert_slot sentinels to derive the token and slot from z.
uint routed_weight_row(uint row, uint rows, uint token_row) {
    if (pc.expert_count == 0u) return row;
    uint expert = arena.data[pc.expert_ids_word + token_row * pc.expert_used + pc.expert_slot];
    return row + min(expert, pc.expert_count - 1u) * rows;
}
