import { Box, Button, CircularProgress, TextField, Typography } from "@mui/material";

interface PromptInputProps {
  prompt: string;
  onPromptChange: (value: string) => void;
  onAnalyze: () => void;
  loading: boolean;
}

const PromptInput = ({ prompt, onPromptChange, onAnalyze, loading }: PromptInputProps) => {
  return (
    <Box display="flex" flexDirection={{ xs: "column", sm: "row" }} gap={2} alignItems={{ sm: "flex-end" }}>
      <Box flex={1}>
        <Typography variant="subtitle2" color="text.secondary" sx={{ mb: 1 }}>
          Clinical prompt
        </Typography>
        <TextField
          value={prompt}
          onChange={(event) => onPromptChange(event.target.value)}
          placeholder="Enter a clinical question"
          fullWidth
          size="small"
        />
      </Box>
      <Button
        variant="contained"
        color="primary"
        onClick={onAnalyze}
        disabled={loading}
        sx={{ minWidth: 140, height: 40 }}
      >
        {loading ? <CircularProgress size={18} color="inherit" /> : "Analyze"}
      </Button>
    </Box>
  );
};

export default PromptInput;
