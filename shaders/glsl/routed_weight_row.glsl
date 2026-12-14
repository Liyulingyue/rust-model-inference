// Z interleaves the projections in a weight group. All-slot dispatches
// flatten [token][rank] before the projection index. Gate and up share an
// input row across ranks, while down consumes one activation per rank.
bool routed_all_slots() {
    return pc.expert_count != 0u && pc.expert_slot >= 0xfffffffeu;
}

uint routed_activation_row() {
    uint item = gl_WorkGroupID.z / pc.group_count;
    return pc.expert_count != 0u && pc.expert_slot == 0xffffffffu
        ? item / pc.expert_used : item;
}

uint routed_output_offset(uint rows, uint stride) {
    uint item = gl_WorkGroupID.z / pc.group_count;
    return item * (routed_all_slots() ? rows : stride);
}

// Ordinary projections have no expert ID buffer. A single-slot dispatch
// retains the caller's strided rows and explicit expert rank.
uint routed_weight_row(uint row, uint rows, uint token_row) {
    if (pc.expert_count == 0u) return row;
    uint index = routed_all_slots() ? gl_WorkGroupID.z / pc.group_count
                                    : token_row * pc.expert_used + pc.expert_slot;
    uint expert = arena.data[pc.expert_ids_word + index];
    return row + min(expert, pc.expert_count - 1u) * rows;
}
