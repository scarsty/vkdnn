// F(4,5) at 0, +/-1, +/-2, +/-1/2 and infinity.
void transform(uint transformStage,in float x[8], out float y[8])
{
    if (transformStage == WINOGRAD_IMAGE_INPUT)
    {
        y[0] = x[0] - x[6] + 5.25 * (x[4] - x[2]);
        y[7] = x[7] - x[1] + 5.25 * (x[3] - x[5]);
        float a = x[2] + x[6] - 4.25 * x[4], b = x[1] + x[5] - 4.25 * x[3];
        y[1] = a + b;
        y[2] = a - b;
        a = x[6] + 0.25 * x[2] - 1.25 * x[4];
        b = 0.5 * x[1] - 2.5 * x[3] + 2.0 * x[5];
        y[3] = a + b;
        y[4] = a - b;
        a = x[6] + 4.0 * x[2] - 5.0 * x[4];
        b = 2.0 * x[1] - 2.5 * x[3] + 0.5 * x[5];
        y[5] = a + b;
        y[6] = a - b;
    }
    else if (p.op == CONV_OP_FILTER && transformStage == WINOGRAD_IMAGE_FILTER)
    {
        // A times the four output-gradient samples.
        y[0] = x[0];
        y[7] = x[3];
        float a = x[0] + x[2], b = x[1] + x[3];
        y[1] = a + b;
        y[2] = a - b;
        a = x[0] + 4.0 * x[2];
        b = 2.0 * x[1] + 8.0 * x[3];
        y[3] = a + b;
        y[4] = a - b;
        a = x[0] + 0.25 * x[2];
        b = 0.5 * x[1] + 0.125 * x[3];
        y[5] = a + b;
        y[6] = a - b;
    }
    else if (p.op == CONV_OP_FILTER)
    {
        // G transpose maps the accumulated components back to five taps.
        float a = (x[1] + x[2]) * (-2.0 / 9.0), b = (x[3] + x[4]) / 90.0, c = (x[5] + x[6]) / 22.5;
        y[0] = x[0] + a + b + 16.0 * c;
        y[2] = a + 4.0 * b + 4.0 * c;
        y[4] = a + 16.0 * b + c + x[7];
        a = (x[1] - x[2]) * (-2.0 / 9.0);
        b = (x[3] - x[4]) / 90.0;
        c = (x[5] - x[6]) / 22.5;
        y[1] = a + 2.0 * b + 8.0 * c;
        y[3] = a + 8.0 * b + 2.0 * c;
    }
    else if (transformStage == WINOGRAD_IMAGE_FILTER)
    {
        y[0] = x[0];
        y[7] = x[4];
        float a = x[0] + x[2] + x[4], b = x[1] + x[3];
        y[1] = (a + b) * (-2.0 / 9.0);
        y[2] = (a - b) * (-2.0 / 9.0);
        a = x[0] + 4.0 * x[2] + 16.0 * x[4];
        b = 2.0 * x[1] + 8.0 * x[3];
        y[3] = (a + b) / 90.0;
        y[4] = (a - b) / 90.0;
        a = 16.0 * x[0] + 4.0 * x[2] + x[4];
        b = 8.0 * x[1] + 2.0 * x[3];
        y[5] = (a + b) / 22.5;
        y[6] = (a - b) / 22.5;
    }
    else
    {
        float a = x[1] + x[2], b = x[3] + x[4], c = x[5] + x[6];
        y[0] = x[0] + a + b + c;
        y[2] = a + 4.0 * b + 0.25 * c;
        a = x[1] - x[2];
        b = x[3] - x[4];
        c = x[5] - x[6];
        y[1] = a + 2.0 * b + 0.5 * c;
        y[3] = a + 8.0 * b + 0.125 * c + x[7];
    }
}
