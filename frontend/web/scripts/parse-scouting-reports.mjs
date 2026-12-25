// Parse scouting reports with the recording page's parser.
// stdin: JSON array of report strings (or null); stdout: JSON array of sections (or null).
// Used by backend/eval/scouting/summarize.py to check frontend compatibility.
import { readFileSync } from 'node:fs';
import { parseScoutingReport } from '../lib/scoutingReport.ts';

const texts = JSON.parse(readFileSync(0, 'utf8'));
process.stdout.write(JSON.stringify(texts.map((text) => parseScoutingReport(text))));
