// Shared 64-lane sum of squares. Reads the row at pc.input_word + base
// and publishes inverse_rms to all lanes of the workgroup.
    // Lane `l` takes every 64th element, so the row is covered in `count / 64`
    // strides by all lanes at once. The Kahan pair is per lane, then the tree
    // below combines the lanes with the same correction, which keeps the result
    // as accurate as the serial chain was.
    precise float sum = 0.0;
    precise float correction = 0.0;
    for (uint index = lane; index < pc.count; index += 64u) {
        float value = uintBitsToFloat(arena.data[pc.input_word + base + index]);
        float square = value * value;
        precise float next = sum + square;
        correction += sum >= square
            ? (sum - next) + square
            : (square - next) + sum;
        sum = next;
    }
    partial[lane] = sum;
    partial_correction[lane] = correction;
    barrier();
    // Six pairwise steps bring 64 lanes to one. Each step needs its own barrier:
    // without one a lane can read a partial another has not written yet.
    for (uint step = 32u; step > 0u; step >>= 1u) {
        if (lane < step) {
            precise float high = partial[lane];
            precise float low = partial_correction[lane];
            precise float other_high = partial[lane + step];
            precise float other_low = partial_correction[lane + step];
            precise float total = high + other_high;
            precise float other_virtual = total - high;
            precise float error =
                (high - (total - other_virtual)) + (other_high - other_virtual);
            error += low + other_low;
            partial[lane] = total + error;
            partial_correction[lane] = error - (partial[lane] - total);
        }
        barrier();
    }
    if (lane == 0u) {
#ifdef RMS_NORM_DIVIDE_RESIDUAL
        // Divide before rounding away the sum's tail: non-power-of-two widths can change Q8 codes.
        float count = float(pc.count);
        precise float mean = divide_finite_normal(partial[0], count);
        float a = uintBitsToFloat(floatBitsToUint(mean) & 0xfffff000u);
        float b = uintBitsToFloat(floatBitsToUint(count) & 0xfffff000u);
        precise float a_low = mean - a;
        precise float b_low = count - b;
        precise float product = mean * count;
        precise float error = ((a * b - product) + a * b_low + a_low * b) + a_low * b_low;
        precise float residual = ((partial[0] - product) - error) + partial_correction[0];
        precise float correction = divide_finite_normal(residual, count);
        precise float mean_square = mean + correction;
        inverse_rms = inverse_sqrt_f32(mean_square + pc.eps);
#else
        precise float mean_square = (partial[0] + partial_correction[0]) / float(pc.count)
            + pc.eps;
#ifdef RMS_NORM_NATIVE_RSQRT
        inverse_rms = inversesqrt(mean_square);
#else
        inverse_rms = inverse_sqrt_f32(mean_square);
#endif
#endif
    }
    barrier();
