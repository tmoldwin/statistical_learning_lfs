param(
    [switch]$SkipPdf
)
$ErrorActionPreference = "Stop"

$repoRoot = "c:\Code\statistical_learning"
$draftPath = Join-Path $repoRoot "paper\draft.md"
$readmePath = Join-Path $repoRoot "README.md"
$htmlPath = Join-Path $repoRoot "paper\draft.html"
$texPath = Join-Path $repoRoot "paper\draft.tex"
$paperDir = Join-Path $repoRoot "paper"

$utf8NoBom = [System.Text.UTF8Encoding]::new($false)
$draft = [System.IO.File]::ReadAllText($draftPath, $utf8NoBom)
$readmeOld = [System.IO.File]::ReadAllText($readmePath, $utf8NoBom)

# --- 1. Sync README.md ---
$codeIdx = $readmeOld.IndexOf("`n# Code")
if ($codeIdx -lt 0) { throw "Could not find # Code section in README.md" }
$codeSection = $readmeOld.Substring($codeIdx)

$body = $draft -replace '\(figures/', '(paper/figures/'
$body = $body -replace '\(\.\./plots/', '(plots/'

$nl = if ($body.Contains("`r`n")) { "`r`n" } else { "`n" }
$firstNl = $body.IndexOf($nl)
$linkBar = "${nl}${nl}> Working manuscript draft ([PDF](paper/draft.pdf) · [LaTeX](paper/draft.tex) · [Markdown](paper/draft.md) · [HTML](paper/draft.html)) · ELSC Annual Retreat 2026 Poster: [PDF](poster/poster.pdf) · [HTML](poster/index.html)"
$body = $body.Substring(0, $firstNl) + $linkBar + $body.Substring($firstNl)

$bt3 = [string]::new([char]96, 3)
$bt1 = [string]::new([char]96, 1)
$body = [regex]::Replace($body, '(?ms)^\$\$\r?\n(.*?)\r?\n\$\$', {
    param($m)
    $bt3 + "math" + $nl + $m.Groups[1].Value + $nl + $bt3
})
$body = [regex]::Replace($body, '(?<!\$)\$(?!\$)([^\$\r\n]+?)(?<!\$)\$(?!\$)', {
    param($m)
    '$' + $bt1 + $m.Groups[1].Value + $bt1 + '$'
})

$finalReadme = $body.TrimEnd() + $nl + $nl + "---" + $nl + $codeSection.TrimStart("`r", "`n")
[System.IO.File]::WriteAllText($readmePath, $finalReadme, $utf8NoBom)

# --- 2. Build paper/draft.html ---
function Format-InlineHtml([string]$text) {
    $mathStore = [System.Collections.Generic.List[string]]::new()
    $t = [regex]::Replace($text, '(?<!\$)\$(?!\$)([^\$\r\n]+?)(?<!\$)\$(?!\$)', {
        param($m)
        $idx = $mathStore.Count
        $mathStore.Add($m.Value)
        "@@MATH_${idx}@@"
    })
    $codeStore = [System.Collections.Generic.List[string]]::new()
    $t = [regex]::Replace($t, '`([^`]+)`', {
        param($m)
        $idx = $codeStore.Count
        $esc = [System.Net.WebUtility]::HtmlEncode($m.Groups[1].Value)
        $codeStore.Add("<code>$esc</code>")
        "@@CODE_${idx}@@"
    })
    $t = [System.Net.WebUtility]::HtmlEncode($t)
    $t = [regex]::Replace($t, '\[([^\]]+)\]\(([^)]+)\)', '<a href="$2">$1</a>')
    $t = [regex]::Replace($t, '\*\*([^*]+)\*\*', '<strong>$1</strong>')
    $t = [regex]::Replace($t, '(?<!\*)\*([^*]+)\*(?!\*)', '<em>$1</em>')
    for ($i = 0; $i -lt $codeStore.Count; $i++) { $t = $t.Replace("@@CODE_${i}@@", $codeStore[$i]) }
    for ($i = 0; $i -lt $mathStore.Count; $i++) { $t = $t.Replace("@@MATH_${i}@@", [System.Net.WebUtility]::HtmlEncode($mathStore[$i])) }
    return $t
}

$lines = $draft -split '\r?\n'
$sb = [System.Text.StringBuilder]::new()
$inUl = $false; $inOl = $false; $inMath = $false; $inRefs = $false
$mathBuf = [System.Text.StringBuilder]::new()

function Close-HtmlLists {
    if ($script:inUl) { [void]$sb.AppendLine("</ul>"); $script:inUl = $false }
    if ($script:inOl) { [void]$sb.AppendLine("</ol>"); $script:inOl = $false }
}

$titleText = "Manuscript Draft"
for ($i = 0; $i -lt $lines.Count; $i++) {
    $line = $lines[$i]
    if ($inMath) {
        if ($line.Trim() -eq '$$') {
            $escM = [System.Net.WebUtility]::HtmlEncode($mathBuf.ToString().Trim())
            $dd = '$$'
            [void]$sb.AppendLine('<div class="math-block">' + $dd + "`n" + $escM + "`n" + $dd + '</div>')
            $mathBuf.Clear() | Out-Null
            $inMath = $false
        } else { [void]$mathBuf.AppendLine($line) }
        continue
    }
    if ($line.Trim() -eq '$$') { Close-HtmlLists; $inMath = $true; $mathBuf.Clear() | Out-Null; continue }
    if ($line.Trim() -eq '') { Close-HtmlLists; continue }
    if ($line.Trim() -eq '---') {
        Close-HtmlLists
        if ($inRefs) { [void]$sb.AppendLine("</div>"); $inRefs = $false }
        [void]$sb.AppendLine("<hr />")
        continue
    }
    if ($line -match '^(#{1,4})\s+(.+)$') {
        Close-HtmlLists
        $lvl = $matches[1].Length
        $hText = $matches[2].Trim()
        if ($lvl -eq 1) { $titleText = $hText }
        if ($inRefs -and $lvl -le 2) { [void]$sb.AppendLine("</div>"); $inRefs = $false }
        [void]$sb.AppendLine("<h$lvl>$(Format-InlineHtml $hText)</h$lvl>")
        if ($lvl -eq 2 -and $hText -eq 'References') { [void]$sb.AppendLine('<div class="references">'); $inRefs = $true }
        continue
    }
    if ($line -match '^!\[([^\]]*)\]\(([^)]+)\)$') {
        Close-HtmlLists
        $alt = [System.Net.WebUtility]::HtmlEncode($matches[1])
        $src = $matches[2]
        $capHtml = ""
        $nextIdx = $i + 1
        while ($nextIdx -lt $lines.Count -and $lines[$nextIdx].Trim() -eq '') { $nextIdx++ }
        if ($nextIdx -lt $lines.Count -and $lines[$nextIdx] -match '^\*\*(Supplementary )?Figure [S0-9]+\.\*\*') {
            $capHtml = Format-InlineHtml $lines[$nextIdx]
            $i = $nextIdx
        }
        [void]$sb.AppendLine("<figure>")
        [void]$sb.AppendLine("  <img src=""$src"" alt=""$alt"" loading=""lazy"" />")
        if ($capHtml -ne "") { [void]$sb.AppendLine("  <figcaption>$capHtml</figcaption>") }
        [void]$sb.AppendLine("</figure>")
        continue
    }
    if ($line -match '^-\s+(.+)$') {
        if ($inOl) { [void]$sb.AppendLine("</ol>"); $inOl = $false }
        if (-not $inUl) { [void]$sb.AppendLine("<ul>"); $inUl = $true }
        [void]$sb.AppendLine("  <li>$(Format-InlineHtml $matches[1])</li>")
        continue
    }
    if ($line -match '^\d+\.\s+(.+)$') {
        if ($inUl) { [void]$sb.AppendLine("</ul>"); $inUl = $false }
        if (-not $inOl) { [void]$sb.AppendLine("<ol>"); $inOl = $true }
        [void]$sb.AppendLine("  <li>$(Format-InlineHtml $matches[1])</li>")
        continue
    }
    Close-HtmlLists
    if ($line.EndsWith("  ") -and ($i + 1) -lt $lines.Count -and $lines[$i + 1].Trim() -ne '') {
        $p1 = Format-InlineHtml $line.TrimEnd()
        $p2 = Format-InlineHtml $lines[$i + 1].Trim()
        $i++
        [void]$sb.AppendLine("<p class=""authors"">$p1<br />$p2</p>")
        continue
    }
    [void]$sb.AppendLine("<p>$(Format-InlineHtml $line)</p>")
}
Close-HtmlLists
if ($inRefs) { [void]$sb.AppendLine("</div>") }

$htmlTemplate = @"
<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>$([System.Net.WebUtility]::HtmlEncode($titleText))</title>
  <link rel="stylesheet" href="https://cdn.jsdelivr.net/npm/katex@0.16.11/dist/katex.min.css" />
  <script defer src="https://cdn.jsdelivr.net/npm/katex@0.16.11/dist/katex.min.js"></script>
  <script defer src="https://cdn.jsdelivr.net/npm/katex@0.16.11/dist/contrib/auto-render.min.js"
    onload="renderMathInElement(document.body, {
      delimiters: [
        {left: '`$`$', right: '`$`$', display: true},
        {left: '`$', right: '`$', display: false}
      ],
      throwOnError: false
    });"></script>
  <style>
    :root { --bg: #fafafa; --paper: #ffffff; --text: #1f2328; --muted: #57606a; --border: #e1e4e8; --accent: #0969da; --code-bg: #f3f4f6; }
    * { box-sizing: border-box; }
    body { margin: 0; padding: 2rem 1rem 4rem; background: var(--bg); color: var(--text); font-family: "Georgia", "Charter", "Cambria", serif; font-size: 17px; line-height: 1.68; }
    main { max-width: 880px; margin: 0 auto; background: var(--paper); padding: 3rem 3.5rem; border: 1px solid var(--border); border-radius: 8px; box-shadow: 0 2px 12px rgba(0,0,0,0.04); }
    h1, h2, h3, h4 { font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif; color: #111827; line-height: 1.25; margin-top: 2rem; margin-bottom: 0.75rem; }
    h1 { font-size: 1.95rem; margin-top: 0; margin-bottom: 0.6rem; letter-spacing: -0.015em; }
    h2 { font-size: 1.38rem; border-bottom: 1px solid var(--border); padding-bottom: 0.35rem; margin-top: 2.4rem; }
    h3 { font-size: 1.12rem; margin-top: 1.8rem; }
    h4 { font-size: 1.0rem; color: #374151; margin-top: 1.4rem; }
    p.authors { font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; font-size: 0.96rem; color: var(--muted); margin-top: 0.2rem; margin-bottom: 1.4rem; }
    p { margin: 0.85rem 0; text-align: justify; hyphens: auto; }
    ul, ol { margin: 0.75rem 0 1rem; padding-left: 1.6rem; }
    li { margin: 0.38rem 0; }
    code { font-family: "Consolas", "SFMono-Regular", Menlo, monospace; font-size: 0.86em; background: var(--code-bg); padding: 0.12em 0.35em; border-radius: 4px; }
    hr { border: 0; border-top: 1px solid var(--border); margin: 2rem 0; }
    figure { margin: 2rem 0; padding: 1rem; background: #ffffff; border: 1px solid var(--border); border-radius: 6px; text-align: center; }
    figure img { max-width: 100%; height: auto; display: block; margin: 0 auto; }
    figcaption { margin-top: 0.9rem; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; font-size: 0.89rem; line-height: 1.5; color: #374151; text-align: left; }
    .math-block { margin: 1.1rem 0; overflow-x: auto; text-align: center; }
    .references p { font-size: 0.93rem; line-height: 1.55; padding-left: 2rem; text-indent: -2rem; text-align: left; margin: 0.55rem 0; }
    a { color: var(--accent); text-decoration: none; }
    a:hover { text-decoration: underline; }
    @media (max-width: 720px) { main { padding: 1.5rem 1.25rem; } body { font-size: 16px; } }
    @media print { body { background: #fff; padding: 0; font-size: 11pt; } main { border: none; box-shadow: none; padding: 0; max-width: none; } figure { break-inside: avoid; border: none; padding: 0.4rem 0; } }
  </style>
</head>
<body>
  <main>
$($sb.ToString())
  </main>
</body>
</html>
"@
[System.IO.File]::WriteAllText($htmlPath, $htmlTemplate, $utf8NoBom)

# --- 3. Build paper/draft.tex ---
function Escape-TexPlain([string]$s) {
    $s = $s.Replace('\', '\textbackslash{}')
    $s = $s.Replace('{', '\{').Replace('}', '\}')
    $s = $s.Replace('&', '\&').Replace('%', '\%').Replace('#', '\#').Replace('_', '\_')
    $s = $s.Replace('~', '\textasciitilde{}').Replace('^', '\textasciicircum{}')
    # Unicode typography & math symbols in prose
    $s = $s.Replace([string][char]0x2014, '---')       # em-dash
    $s = $s.Replace([string][char]0x2013, '--')        # en-dash
    $s = $s.Replace([string][char]0x2018, '`').Replace([string][char]0x2019, "'")
    $s = $s.Replace([string][char]0x201C, '``').Replace([string][char]0x201D, "''")
    $s = $s.Replace([string][char]0x2248, '$\approx$') # ≈
    $s = $s.Replace([string][char]0x2264, '$\leq$')    # ≤
    $s = $s.Replace([string][char]0x2265, '$\geq$')    # ≥
    $s = $s.Replace([string][char]0x2192, '$\rightarrow$') # →
    $s = $s.Replace([string][char]0x00B1, '$\pm$')     # ±
    $s = $s.Replace([string][char]0x2212, '$-$')       # − (minus)
    $s = $s.Replace([string][char]0x2605, '$\star$')   # ★
    $s = $s.Replace([string][char]0x00B7, '$\cdot$')   # ·
    $s = $s.Replace([string][char]0x00D7, '$\times$')  # ×
    $s = $s.Replace([string][char]0x0394, '$\Delta$')  # Δ
    $s = $s.Replace([string][char]0x2022, '$\bullet$') # •
    $s = $s.Replace([string][char]0x03B5, '$\varepsilon$') # ε
    $s = $s.Replace([string][char]0x00F3, "\'o")       # ó
    $s = $s.Replace([string][char]0x00F6, '\"o')       # ö
    $s = $s.Replace([string][char]0x0142, '\l{}')      # ł
    return $s
}

function Format-InlineTex([string]$text) {
    $mathStore = [System.Collections.Generic.List[string]]::new()
    $t = [regex]::Replace($text, '(?<!\$)\$(?!\$)([^\$\r\n]+?)(?<!\$)\$(?!\$)', {
        param($m)
        $idx = $mathStore.Count
        $mathStore.Add($m.Value)
        "@@MATH${idx}@@"
    })
    $codeStore = [System.Collections.Generic.List[string]]::new()
    $t = [regex]::Replace($t, '`([^`]+)`', {
        param($m)
        $idx = $codeStore.Count
        $esc = Escape-TexPlain $m.Groups[1].Value
        $codeStore.Add("\texttt{$esc}")
        "@@CODE${idx}@@"
    })
    $t = Escape-TexPlain $t
    # Bold **...** then italic *...*
    $t = [regex]::Replace($t, '\*\*([^*]+)\*\*', '\textbf{$1}')
    $t = [regex]::Replace($t, '(?<!\*)\*([^*]+)\*(?!\*)', '\emph{$1}')
    for ($i = 0; $i -lt $codeStore.Count; $i++) { $t = $t.Replace("@@CODE${i}@@", $codeStore[$i]) }
    for ($i = 0; $i -lt $mathStore.Count; $i++) { $t = $t.Replace("@@MATH${i}@@", $mathStore[$i]) }
    return $t
}

$texBody = [System.Text.StringBuilder]::new()
$tInUl = $false; $tInOl = $false; $tInMath = $false; $tInRefs = $false; $tInAbstract = $false
$tMathBuf = [System.Text.StringBuilder]::new()
$tTitle = ""; $tAuthors = ""; $tAffil = ""

function Close-TexLists {
    if ($script:tInUl) { [void]$texBody.AppendLine('\end{itemize}'); $script:tInUl = $false }
    if ($script:tInOl) { [void]$texBody.AppendLine('\end{enumerate}'); $script:tInOl = $false }
}

for ($i = 0; $i -lt $lines.Count; $i++) {
    $line = $lines[$i]
    if ($tInMath) {
        if ($line.Trim() -eq '$$') {
            [void]$texBody.AppendLine('\begin{equation*}')
            [void]$texBody.AppendLine($tMathBuf.ToString().Trim())
            [void]$texBody.AppendLine('\end{equation*}')
            $tMathBuf.Clear() | Out-Null
            $tInMath = $false
        } else { [void]$tMathBuf.AppendLine($line) }
        continue
    }
    if ($line.Trim() -eq '$$') { Close-TexLists; $tInMath = $true; $tMathBuf.Clear() | Out-Null; continue }
    if ($line.Trim() -eq '') { Close-TexLists; continue }
    if ($line.Trim() -eq '---') {
        Close-TexLists
        if ($tInAbstract) { [void]$texBody.AppendLine('\end{abstract}'); $tInAbstract = $false }
        if ($tInRefs) { [void]$texBody.AppendLine('\end{reflist}'); $tInRefs = $false }
        continue
    }

    # H1 Title
    if ($line -match '^#\s+(.+)$') {
        $tTitle = Format-InlineTex $matches[1].Trim()
        continue
    }
    # Author + affiliation block at top
    if ($tAuthors -eq "" -and $line.EndsWith("  ") -and ($i + 1) -lt $lines.Count) {
        $tAuthors = Format-InlineTex ($line.TrimEnd() -replace '^\*\*|\*\*$', '')
        $tAffil = Format-InlineTex $lines[$i + 1].Trim()
        $i++
        continue
    }

    # Headings
    if ($line -match '^(#{2,4})\s+(.+)$') {
        Close-TexLists
        if ($tInAbstract) { [void]$texBody.AppendLine('\end{abstract}'); $tInAbstract = $false }
        if ($tInRefs) { [void]$texBody.AppendLine('\end{reflist}'); $tInRefs = $false }
        $lvl = $matches[1].Length
        $hRaw = $matches[2].Trim()
        if ($lvl -eq 2 -and $hRaw -eq 'Abstract') {
            [void]$texBody.AppendLine('\begin{abstract}')
            $tInAbstract = $true
            continue
        }
        if ($lvl -eq 2 -and $hRaw -eq 'Highlights') {
            [void]$texBody.AppendLine('\section*{Highlights}')
            continue
        }
        if ($lvl -eq 2 -and $hRaw -eq 'References') {
            [void]$texBody.AppendLine('\clearpage')
            [void]$texBody.AppendLine('\section*{References}')
            [void]$texBody.AppendLine('\begin{reflist}')
            $tInRefs = $true
            continue
        }
        if ($lvl -eq 2 -and $hRaw -eq 'Supplementary Material') {
            [void]$texBody.AppendLine('\clearpage')
            [void]$texBody.AppendLine('\section*{Supplementary Material}')
            continue
        }
        # Strip manual numbering like "1. " or "2.1 " for clean LaTeX \section* / \subsection*
        $hTex = Format-InlineTex $hRaw
        if ($lvl -eq 2) { [void]$texBody.AppendLine("\section*{$hTex}") }
        elseif ($lvl -eq 3) { [void]$texBody.AppendLine("\subsection*{$hTex}") }
        elseif ($lvl -eq 4) { [void]$texBody.AppendLine("\subsubsection*{$hTex}") }
        continue
    }

    # Image + caption
    if ($line -match '^!\[([^\]]*)\]\(([^)]+)\)$') {
        Close-TexLists
        $src = $matches[2]
        if ($src -eq '../plots/training_diagram/02_bptt_and_rnn.svg') {
            $src = 'figures/demo/fig02_bptt_and_rnn.png'
        }
        $capTex = ""
        $nextIdx = $i + 1
        while ($nextIdx -lt $lines.Count -and $lines[$nextIdx].Trim() -eq '') { $nextIdx++ }
        if ($nextIdx -lt $lines.Count -and $lines[$nextIdx] -match '^\*\*(Supplementary )?Figure [S0-9]+\.\*\*') {
            $capTex = Format-InlineTex $lines[$nextIdx]
            $i = $nextIdx
        }
        [void]$texBody.AppendLine('\begin{figure}[htbp]')
        [void]$texBody.AppendLine('  \centering')
        [void]$texBody.AppendLine("  \includegraphics[width=\textwidth,height=0.70\textheight,keepaspectratio]{$src}")
        if ($capTex -ne "") {
            [void]$texBody.AppendLine("  \caption*{$capTex}")
        }
        [void]$texBody.AppendLine('\end{figure}')
        continue
    }

    # Lists
    if ($line -match '^-\s+(.+)$') {
        if ($tInOl) { [void]$texBody.AppendLine('\end{enumerate}'); $tInOl = $false }
        if (-not $tInUl) { [void]$texBody.AppendLine('\begin{itemize}'); $tInUl = $true }
        [void]$texBody.AppendLine("  \item $(Format-InlineTex $matches[1])")
        continue
    }
    if ($line -match '^\d+\.\s+(.+)$') {
        if ($tInUl) { [void]$texBody.AppendLine('\end{itemize}'); $tInUl = $false }
        if (-not $tInOl) { [void]$texBody.AppendLine('\begin{enumerate}'); $tInOl = $true }
        [void]$texBody.AppendLine("  \item $(Format-InlineTex $matches[1])")
        continue
    }

    Close-TexLists
    if ($tInAbstract -and $line -match '^\*\*Keywords:\*\*') {
        [void]$texBody.AppendLine('\end{abstract}')
        $tInAbstract = $false
        [void]$texBody.AppendLine("\noindent $(Format-InlineTex $line)\par\medskip")
        continue
    }
    if ($tInRefs) {
        [void]$texBody.AppendLine("\item $(Format-InlineTex $line)")
        continue
    }
    [void]$texBody.AppendLine("$(Format-InlineTex $line)`n")
}
Close-TexLists
if ($tInAbstract) { [void]$texBody.AppendLine('\end{abstract}') }
if ($tInRefs) { [void]$texBody.AppendLine('\end{reflist}') }

$texDoc = @"
\documentclass[11pt]{article}
\usepackage[margin=0.95in]{geometry}
\usepackage[T1]{fontenc}
\usepackage[utf8]{inputenc}
\usepackage{lmodern}
\usepackage{microtype}
\usepackage{amsmath,amssymb}
\usepackage{graphicx}
\usepackage[font=small,labelfont=bf,justification=justified,singlelinecheck=false]{caption}
\usepackage{enumitem}
\usepackage{titlesec}
\usepackage[hidelinks]{hyperref}

\setlist{nosep, leftmargin=1.5em}
\titlespacing*{\section}{0pt}{1.4em}{0.5em}
\titlespacing*{\subsection}{0pt}{1.1em}{0.35em}
\titlespacing*{\subsubsection}{0pt}{0.8em}{0.25em}
\setlength{\parskip}{0.45em}
\setlength{\parindent}{0pt}

\newenvironment{reflist}{%
  \begin{list}{}{%
    \setlength{\leftmargin}{1.8em}%
    \setlength{\itemindent}{-1.8em}%
    \setlength{\itemsep}{0.35em}%
    \setlength{\parsep}{0pt}%
    \small
  }%
}{\end{list}}

\title{\textbf{$tTitle}}
\author{$tAuthors \\ \small\textit{$tAffil}}
\date{}

\begin{document}
\maketitle
\vspace{-1.2em}

$($texBody.ToString())
\end{document}
"@

[System.IO.File]::WriteAllText($texPath, $texDoc, $utf8NoBom)

# --- 4. Compile paper/draft.pdf ---
$pdfStatus = "skipped"
if (-not $SkipPdf) {
    Push-Location $paperDir
    try {
        $tmpJob = "draft_tmp_" + [System.Diagnostics.Process]::GetCurrentProcess().Id
        & pdflatex -interaction=nonstopmode -halt-on-error "-jobname=$tmpJob" draft.tex > $null
        if ($LASTEXITCODE -ne 0) { throw "pdflatex pass 1 failed (exit $LASTEXITCODE)" }
        & pdflatex -interaction=nonstopmode -halt-on-error "-jobname=$tmpJob" draft.tex > $null
        if ($LASTEXITCODE -ne 0) { throw "pdflatex pass 2 failed (exit $LASTEXITCODE)" }
        Remove-Item -Force "$tmpJob.aux", "$tmpJob.log", "$tmpJob.out", draft.aux, draft.log, draft.out, draft_build.aux, draft_build.log, draft_build.out -ErrorAction SilentlyContinue
        try {
            Move-Item -Force "$tmpJob.pdf" draft.pdf
            $pdfInfo = Get-Item (Join-Path $paperDir "draft.pdf")
            $pdfStatus = "OK ($([math]::Round($pdfInfo.Length / 1MB, 2)) MB)"
        } catch {
            try {
                Move-Item -Force "$tmpJob.pdf" draft_build.pdf
                $pdfStatus = "LOCKED (draft.pdf open; updated draft_build.pdf)"
            } catch {
                $pdfStatus = "LOCKED (saved as $tmpJob.pdf)"
            }
        }
    } finally {
        Pop-Location
    }
}

$stripped = [regex]::Replace($finalReadme, '\$`[^`]+`\$', "")
$bareDollars = [regex]::Matches($stripped, '\$').Count
Write-Host "Synced README.md (bare `$: $bareDollars), built draft.html, built draft.tex, compiled draft.pdf: $pdfStatus"
