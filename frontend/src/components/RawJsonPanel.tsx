import {
  Accordion,
  AccordionDetails,
  AccordionSummary,
  Box,
  Button,
  Snackbar,
  Tooltip,
  Typography,
} from "@mui/material";
import ExpandMoreIcon from "@mui/icons-material/ExpandMore";
import ContentCopyIcon from "@mui/icons-material/ContentCopy";
import FileDownloadIcon from "@mui/icons-material/FileDownload";
import CheckIcon from "@mui/icons-material/Check";
import { useState } from "react";

type Props = {
  title: string;
  filename?: string;
  data: object | null;
};

export function RawJsonPanel({ title, filename, data }: Props) {
  const [copied, setCopied] = useState(false);

  if (!data) return null;

  const json = JSON.stringify(data, null, 2);

  const handleCopy = async (e: React.MouseEvent) => {
    e.stopPropagation();
    await navigator.clipboard.writeText(json);
    setCopied(true);
    setTimeout(() => setCopied(false), 2000);
  };

  const handleDownload = (e: React.MouseEvent) => {
    e.stopPropagation();
    const blob = new Blob([json], { type: "application/json" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = filename ?? `${title.replace(/\s+/g, "_").toLowerCase()}.json`;
    a.click();
    URL.revokeObjectURL(url);
  };

  return (
    <>
      <Accordion
        sx={{
          mt: 1.5,
          border: "1px solid rgba(0,0,0,0.08)",
          boxShadow: "none",
          borderRadius: "12px !important",
          "&:before": { display: "none" },
          "&.Mui-expanded": { mt: 1.5 },
        }}
      >
        <AccordionSummary
          expandIcon={<ExpandMoreIcon />}
          sx={{ px: 2.5, py: 0.5, "& .MuiAccordionSummary-content": { my: 1 } }}
        >
          <Box
            sx={{
              display: "flex",
              alignItems: "center",
              justifyContent: "space-between",
              width: "100%",
              pr: 1,
            }}
          >
            <Typography variant="body2" fontWeight={600} color="text.primary">
              {title}
            </Typography>
            <Box sx={{ display: "flex", gap: 1 }} onClick={(e) => e.stopPropagation()}>
              <Tooltip title={copied ? "Copied!" : "Copy JSON"} placement="top">
                <Button
                  size="small"
                  variant="text"
                  startIcon={copied ? <CheckIcon sx={{ fontSize: 14 }} /> : <ContentCopyIcon sx={{ fontSize: 14 }} />}
                  onClick={handleCopy}
                  sx={{
                    fontSize: 11,
                    px: 1.2,
                    py: 0.4,
                    minWidth: 0,
                    color: copied ? "success.main" : "text.secondary",
                    border: "none",
                    "&:hover": { bgcolor: "rgba(0,0,0,0.04)" },
                  }}
                >
                  {copied ? "Copied" : "Copy"}
                </Button>
              </Tooltip>
              <Tooltip title="Download as .json" placement="top">
                <Button
                  size="small"
                  variant="text"
                  startIcon={<FileDownloadIcon sx={{ fontSize: 14 }} />}
                  onClick={handleDownload}
                  sx={{
                    fontSize: 11,
                    px: 1.2,
                    py: 0.4,
                    minWidth: 0,
                    color: "text.secondary",
                    border: "none",
                    "&:hover": { bgcolor: "rgba(0,0,0,0.04)" },
                  }}
                >
                  Download
                </Button>
              </Tooltip>
            </Box>
          </Box>
        </AccordionSummary>
        <AccordionDetails sx={{ px: 2.5, pb: 2.5, pt: 0 }}>
          <Box
            component="pre"
            sx={{
              whiteSpace: "pre-wrap",
              wordBreak: "break-word",
              fontSize: 11.5,
              fontFamily: "JetBrains Mono, 'Fira Mono', monospace",
              lineHeight: 1.65,
              background: "#F7F6F2",
              p: 2,
              borderRadius: 2,
              border: "1px solid rgba(0,0,0,0.06)",
              maxHeight: 480,
              overflowY: "auto",
              color: "#2C2C2A",
            }}
          >
            {json}
          </Box>
        </AccordionDetails>
      </Accordion>
      <Snackbar
        open={copied}
        autoHideDuration={2000}
        onClose={() => setCopied(false)}
        message="JSON copied to clipboard"
        anchorOrigin={{ vertical: "bottom", horizontal: "center" }}
      />
    </>
  );
}
