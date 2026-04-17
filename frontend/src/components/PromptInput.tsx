import { Box, Button, TextField, Typography } from "@mui/material";

type Props = {
  prompt: string;
  onChange: (value: string) => void;
  onAnalyze: () => void;
  loading: boolean;
};

export function PromptInput({ prompt, onChange, onAnalyze, loading }: Props) {
  return (
    <Box sx={{ display: "flex", flexDirection: "column", gap: 2 }}>
      <Typography variant="h5">Grounding Spectrum</Typography>
      <Typography variant="body2">
        Enter a clinical prompt to generate a response and score grounding per segment.
      </Typography>
      <TextField
        multiline
        minRows={4}
        value={prompt}
        onChange={(e) => onChange(e.target.value)}
        placeholder="Enter clinical prompt..."
      />
      <Box sx={{ display: "flex", justifyContent: "flex-end" }}>
        <Button variant="contained" onClick={onAnalyze} disabled={loading}>
          {loading ? "Analyzing..." : "Analyze"}
        </Button>
      </Box>
    </Box>
  );
}

