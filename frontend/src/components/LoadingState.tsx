import { Box, Step, StepLabel, Stepper, Typography } from "@mui/material";

const steps = ["Generating", "Tracing", "Aligning", "Scoring"];

export function LoadingState({ activeStep }: { activeStep: number }) {
  return (
    <Box sx={{ mt: 3 }}>
      <Typography variant="body2" sx={{ mb: 1 }}>
        Processing pipeline…
      </Typography>
      <Stepper activeStep={activeStep} alternativeLabel>
        {steps.map((label) => (
          <Step key={label}>
            <StepLabel>{label}</StepLabel>
          </Step>
        ))}
      </Stepper>
    </Box>
  );
}

