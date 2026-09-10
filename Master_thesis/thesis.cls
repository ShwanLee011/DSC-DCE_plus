%-------------------------------------------------------------------------------
% 本文件係採用創用 "CC 姓名標示-非商業性-相同方式分享 3.0 台灣" 授權條款授權
% (https://creativecommons.org/licenses/by-nc-sa/3.0/tw/legalcode)
%
% 本授權條款允許使用者重製、散布、傳輸以及修改著作，但不得為商業目的之使用。若使
% 用者修改該著作時，僅得依本授權條款或與本授權條款類似者來散布該衍生作品。使用時
% 必須按照著作人指定的方式表彰其姓名。
%-------------------------------------------------------------------------------
% Author: LiCheng Feng (indigo40123@gmail.com)
% Source: https://github.com/indigo40123/NYCU-Thesis-Template
%-------------------------------------------------------------------------------
\ProvidesClass{thesis}[2022/02/25 V2.0]
\NeedsTeXFormat{LaTeX2e}

%-------------------------------------------------------------------------------
% Document Options Declaration
%-------------------------------------------------------------------------------

% Inherent existing options from book document class
\DeclareOption*{\PassOptionsToClass{\CurrentOption}{book}}

% Declare options for thesis types: (default: master)
%   thesis(master) or dissertation(phd)
\newif\ifTHESISOPTIONmaster         \THESISOPTIONmastertrue
\newif\ifTHESISOPTIONphd            \THESISOPTIONphdfalse

\DeclareOption{master}{\THESISOPTIONmastertrue\THESISOPTIONphdfalse}
\DeclareOption{phd}{\THESISOPTIONmasterfalse\THESISOPTIONphdtrue}

% Declare options for the language used in thesis: (default: english)
%   en(English) or zh(Chinese)
\newif\ifTHESISOPTIONen             \THESISOPTIONentrue
\newif\ifTHESISOPTIONzh             \THESISOPTIONzhfalse

\DeclareOption{en}{\THESISOPTIONentrue\THESISOPTIONzhfalse}
\DeclareOption{zh}{\THESISOPTIONenfalse\THESISOPTIONzhtrue}

% Declare binding option: (default: disabled)
%   depending on the mode of thesis format:
%     review: disabled
%     draft : disabled
%     final : enabled
\newif\ifTHESISOPTIONbinding      \THESISOPTIONbindingfalse
\DeclareOption{binding}{\THESISOPTIONbindingtrue}

% Declare options for print modes: (default: draft)
%   review: for thesis writing (hide all front matters)
%   draft : draft for defence
%   final : print version
\newif\ifTHESISOPTIONreview         \THESISOPTIONreviewfalse
\newif\ifTHESISOPTIONdraft          \THESISOPTIONdrafttrue
\newif\ifTHESISOPTIONfinal          \THESISOPTIONfinalfalse

\DeclareOption{review}{\THESISOPTIONreviewtrue
                       \THESISOPTIONdraftfalse
                       \THESISOPTIONfinalfalse
                       \THESISOPTIONbindingfalse}

\DeclareOption{draft}{\THESISOPTIONreviewfalse
                      \THESISOPTIONdrafttrue
                      \THESISOPTIONfinalfalse
                      \THESISOPTIONbindingfalse}

\DeclareOption{final}{\THESISOPTIONreviewfalse
                      \THESISOPTIONdraftfalse
                      \THESISOPTIONfinaltrue
                      \THESISOPTIONbindingtrue}

% Declare watermark option: (default: disabled)
%   depending on the mode of thesis format:
%     review: never shown
%     draft : print "DRAFT" in the background
%     final : print the watermark specified by \watermark{}
\newif\ifTHESISOPTIONwatermark      \THESISOPTIONwatermarkfalse
\DeclareOption{watermark}{\THESISOPTIONwatermarktrue}

% Load basic options
\ProcessOptions
\RequirePackage{fix-cm}
\LoadClass[a4paper,12pt,oneside]{book}

%-------------------------------------------------------------------------------
% Basic Packages
%-------------------------------------------------------------------------------

\usepackage[CJKchecksingle, CJKmath=true]{xeCJK}
                          % for Chinese typing
\usepackage{fontspec}     % for font selection
\usepackage{indentfirst}  % indention (Windows need this package)
\usepackage{setspace}     % for \doublespacing & \begin{spacing}
\usepackage{tikz}         % for watermark position configuration
\usepackage{eso-pic}      % for watermark
\usepackage[xetex, hidelinks]{hyperref}  % for index
\usepackage{geometry}     % page margin setting
\usepackage{emptypage}    % clear page number in empty even pages
\usepackage{afterpage}    % adding blank page after cover & title page (twoside)
\usepackage{lipsum}       % generating text for testing
\usepackage{comment}      % for conditionally excluded environments
\usepackage[retainorgcmds]{IEEEtrantools}  % for \bstctlcite
\usepackage{xCJKnumb}     % coverting arabic number to chinese number
\usepackage{amssymb}
\usepackage{titlesec}     % formating titles of sectioning
\usepackage{titletoc}     % formating titles in toc
\usepackage{tocloft}	  % centering toc, lof, and lot
% List of Figures
\renewcommand{\cftfigpresnum}{Figure~}
\renewcommand{\cftfigaftersnum}{\quad}
\setlength{\cftfignumwidth}{5.2em}
% List of Tables
\renewcommand{\cfttabpresnum}{Table~}
\renewcommand{\cfttabaftersnum}{\quad}
\setlength{\cfttabnumwidth}{5em}

\usepackage{caption}	  % for subfigure
\usepackage[labelformat=simple]{subcaption} % for subfigure
\captionsetup[subfigure]{justification=centering}
\usepackage[chapter]{algorithm}  % formating the numbering of algorithm label
\usepackage{siunitx}
\usepackage{placeins}
\usepackage{booktabs,threeparttable,siunitx,makecell,textcomp}
\sisetup{per-mode=symbol, group-separator={,}, detect-weight, detect-family}
\usepackage{tabularx}
\renewcommand{\tabularxcolumn}[1]{>{\centering\arraybackslash}m{#1}} % X欄上下置中
\usepackage{array}
\renewcommand{\arraystretch}{1.15}
\usepackage[export]{adjustbox}
\usepackage{xurl}

%-------------------------------------------------------------------------------
% Page Format
%-------------------------------------------------------------------------------
% Page margin
\ifTHESISOPTIONbinding  % only valid in final mode
  \geometry{left=3 cm, right=2 cm, top=3 cm, bottom=3 cm}%
\else
  \geometry{left=2.5 cm, right=2.5 cm, top=3 cm, bottom=3 cm}%
\fi

% Position of page number
\pagestyle{plain}
\setlength{\footskip}{1.5cm}

% Double spacing
\doublespacing

%-------------------------------------------------------------------------------
% English Font Setting
%-------------------------------------------------------------------------------

% Main font for English
\newcommand{\mainfont}[1]{%
\ifx&#1&%
  \setmainfont[Ligatures=TeX]{Times New Roman}
\else
  \setmainfont[Ligatures=TeX]{#1}
\fi
}

% Sans-serif font for English
\newcommand{\sansfont}[1]{%
\ifx&#1&%
  \setsansfont[Ligatures=TeX]{Arial}
\else
  \setsansfont[Ligatures=TeX]{#1}
\fi
}

%-------------------------------------------------------------------------------
% Chinese Font Setting
%-------------------------------------------------------------------------------

% Main (serif) font for Chinese
\newcommand{\mainfontzh}[1]{%
\ifx&#1&%
  \IfFontExistsTF{AR PL KaitiM Big5}{%
    \setCJKmainfont[AutoFakeBold=2]{AR PL KaitiM Big5}% 文鼎中楷
  }{%
    \IfFontExistsTF{DFKai-SB}{%
      \setCJKmainfont[AutoFakeBold=2]{DFKai-SB}% Windows 標楷體
    }{%
      \setCJKmainfont[AutoFakeBold=2]{FandolKai}% TeX Live fallback
    }%
  }%
\else
  \setCJKmainfont[AutoFakeBold=2]{#1}
\fi
}

% Sans-serif font for Chinese
\newcommand{\sansfontzh}[1]{%
\ifx&#1&%
  \IfFontExistsTF{PMingLiU}{%
    \setCJKsansfont{PMingLiU}% 新細明體
  }{%
    \IfFontExistsTF{Noto Sans CJK TC}{%
      \setCJKsansfont{Noto Sans CJK TC}%
    }{%
      \setCJKsansfont{FandolHei}% TeX Live fallback
    }%
  }%
\else
  \setCJKsansfont{#1}
\fi
}

% Monospaced Chinese font used inside \texttt{...}
\IfFontExistsTF{Noto Sans Mono CJK TC}{%
  \setCJKmonofont{Noto Sans Mono CJK TC}%
}{%
  \setCJKmonofont{FandolFang}% TeX Live fallback
}

% Enable line break for chinese
\XeTeXlinebreaklocale "zh"
\XeTeXlinebreakskip = 0pt plus 1pt
\setlength{\emergencystretch}{2em}

%-------------------------------------------------------------------------------
% Macros
%-------------------------------------------------------------------------------

% Chinese title of the thesis/dissertation
\def\titlezh#1{\gdef\@titlezh{#1}}

% The year and month the completed thesis is submitted in English
\def\degreeyear#1{\gdef\@degreeyear{#1}}
\def\degreemonth#1{\gdef\@degreemonth{#1}}

% The year and month the completed thesis is submitted in Chinese
\def\degreeyearzh#1{\gdef\@degreeyearzh{#1}}

% The year use in page2
\def\nation#1{\gdef\@nation{#1}}

% The month use in page2
\def\yearmonth#1{\gdef\@yearmonth{#1}}

% The full (unabbreviated) name of the degree
\def\degree#1{\gdef\@degree{#1}}

% The name of your degree's field (e.g. Psychology, Computer Science)
\def\field#1{\gdef\@field{#1}}

% The type of thesis in English
\def\thesistype#1{\gdef\@thesistype{#1}}

% The type of thesis in Chinese
\def\thesistypezh#1{\gdef\@thesistypezh{#1}}

% The name of the institute in English
\def\institute#1{\gdef\@institute{#1}}

% The name of the institute in Chinese
\def\institutezh#1{\gdef\@institutezh{#1}}

% The name of college in English
\def\college#1{\gdef\@college{#1}}

% The name of university in English
\def\university#1{\gdef\@university{#1}}

% The name of university in Chinese
\def\universityzh#1{\gdef\@universityzh{#1}}

% The location of university
\def\location#1{\gdef\@location{#1}}

% The name of advisor in English
\def\advisor#1{\gdef\@advisor{#1}}

% The name of advisor (last first)
\def\advisorlastfirst#1{\gdef\@advisorlastfirst{#1}}

% The name of author (last first)
\def\authorlastfirst#1{\gdef\@authorlastfirst{#1}}

% The name of advisor in Chinese
\def\advisorzh#1{\gdef\@advisorzh{#1}}

% The name of co-advisor A in English
\def\coadvisorA#1{\gdef\@coadvisorA{#1}}

% The name of co-advisor A in Chinese
\def\coadvisorAzh#1{\gdef\@coadvisorAzh{#1}}

% The name of co-advisor B in English
\def\coadvisorB#1{\gdef\@coadvisorB{#1}}

% The name of co-advisor B in Chinese
\def\coadvisorBzh#1{\gdef\@coadvisorBzh{#1}}

% The name of the author in Chinese
\def\authorzh#1{\gdef\@authorzh{#1}}

% The path to watermark
\def\watermark#1{\gdef\@watermark{#1}}

% Title of Acknowledgement
\def\acktitle#1{\gdef\@acktitle{#1}}

% Title of Table of Contents
\def\toctitle#1{\gdef\@toctitle{#1}}

% Title of List of Figures
\def\loftitle#1{\gdef\@loftitle{#1}}

% Title of List of Tables
\def\lottitle#1{\gdef\@lottitle{#1}}

% Title of List of Bibliography
\def\bibtitle#1{\gdef\@bibtitle{#1}}

% Title of Curriculum Vitae
\def\cvtitle#1{\gdef\@cvtitle{#1}}

% Title of List of Publications
\def\loptitle#1{\gdef\@loptitle{#1}}

% Number of frontpages reserved for 授權書 and 審定書
\def\reservedfrontpages#1{\gdef\@reservedfrontpages{#1}}

%-------------------------------------------------------------------------------
% Default Values for Macros
%-------------------------------------------------------------------------------

% Define macros related to degree
\ifTHESISOPTIONmaster
  \thesistype{Master Thesis}%
  \thesistypezh{碩士論文}%
  \degree{Master of Science}%
  \reservedfrontpages{0}% 授權書 + 中文審定書
\else
  \thesistype{Doctoral Dissertation}%
  \thesistypezh{博士論文}%
  \degree{Doctor of Philosophy}%
  \reservedfrontpages{0}% 授權書 + 中文審定書 + 英文審定書
\fi

% Define language-related macros for front pages and back pages
\ifTHESISOPTIONzh
  \acktitle{誌謝}%
  \toctitle{目錄}%
  \loftitle{圖目錄}%
  \lottitle{表目錄}%
  \bibtitle{參考文獻}%
  \cvtitle{自傳}%
  \loptitle{著作目錄}%
\else
  \acktitle{誌謝}%
  \toctitle{Table of Contents}%
  \loftitle{List of Figures}%
  \lottitle{List of Tables}%
  \ifTHESISOPTIONmaster
    \bibtitle{References}%
  \else
    \bibtitle{Bibliography}%
  \fi
  \cvtitle{Curriculum Vitae}%
  \loptitle{List of Publications}%
\fi

%-------------------------------------------------------------------------------
% Table of Contents, List of Figures, and List of Tables
%-------------------------------------------------------------------------------

% Place the titles of ToC, LoF, and LoT to center and set the font of the titles
\renewcommand{\cfttoctitlefont}{\hspace*{\fill}\Huge\bfseries}
\renewcommand{\cftaftertoctitle}{\hspace*{\fill}}
\renewcommand{\cftlottitlefont}{\hspace*{\fill}\Huge\bfseries}
\renewcommand{\cftafterlottitle}{\hspace*{\fill}}
\renewcommand{\cftloftitlefont}{\hspace*{\fill}\Huge\bfseries}
\renewcommand{\cftafterloftitle}{\hspace*{\fill}}

% Set the language used in ToC, LoF, and LoT
\ifTHESISOPTIONzh
  \renewcommand{\contentsname}{\makebox[3em][s]{\@toctitle}}%
  \renewcommand{\listfigurename}{\makebox[4em][s]{\@loftitle}}%
  \renewcommand{\listtablename}{\makebox[4em][s]{\@lottitle}}%
  \renewcommand{\tablename}{表}%
  \renewcommand{\figurename}{圖}%
\else
  \renewcommand{\contentsname}{\@toctitle}%
  \renewcommand{\listfigurename}{\@loftitle}%
  \renewcommand{\listtablename}{\@lottitle}%
\fi

% Set the chapter numbering to Chinese number in ToC
\ifTHESISOPTIONzh
  \titlecontents{chapter}[0pt]{}%
  {\bfseries\xCJKnumber{\thecontentslabel}、\hspace{0.5em}}{}%
  {\cftdotfill{\cftdotsep}\contentspage}%
\else
% Format the chapter numbering in ToC when using English
  \titlecontents{chapter}[0pt]{}%
  % Fix the chapter number within a box no matter it has 1 or 2 digits
  {\bfseries\makebox[1em][l]{\thecontentslabel}\hspace{0.25em}}{}%
  {\cftdotfill{\cftdotsep}\contentspage}%
\fi

% Adjust the position of the title of ToC, LoF, and LoT
\renewcommand\cftbeforetoctitleskip{-0.5cm}
\renewcommand\cftbeforeloftitleskip{-0.5cm}
\renewcommand\cftbeforelottitleskip{-0.5cm}

% A wraper to generate toc, lof, and lot
\def\maketocs{%
\ifTHESISOPTIONreview\else
% Table of Contents
  \cleardoublepage
  \phantomsection
  \addcontentsline{toc}{chapter}{\textbf{\@toctitle}}%
  \tableofcontents
% List of Figures
  \cleardoublepage
  \phantomsection
  \addcontentsline{toc}{chapter}{\textbf{\@loftitle}}%
  \listoffigures
% List of Tables
  \cleardoublepage
  \phantomsection
  \addcontentsline{toc}{chapter}{\textbf{\@lottitle}}%
  \listoftables
\fi
}

%-------------------------------------------------------------------------------
% Chapters
%-------------------------------------------------------------------------------

% Set the position of chapter label and title
\ifTHESISOPTIONzh
  \titleformat{\chapter}[block]% (place label and title body at the same line)
  {\centering\Huge\bfseries}%
  {\xCJKnumber{\thechapter}、\hspace{0.5em}}% (X、 ...)
  {0em}{}%
\else
  \titleformat{\chapter}[display]
  {\raggedleft\Huge\bfseries}%
  {\vspace{-1em}% Adjust space above the top line
   \rule{\textwidth}{1.1pt}\\% Thicker top line
   \vspace{-0.8em}% Space between top line and chapter number
   \chaptertitlename\ \thechapter\\% Chapter number
   \vspace{-1.4em}% Space between chapter number and bottom line
   \rule{\textwidth}{1.1pt}\\% Thicker bottom line
   \vspace{-1em}% Adjust space below the bottom line
  }%
  {0em}{}
\fi
%
% The following is the original chapter title format and label numbering style
% suggested by NCTU Thesis Format. But, such an English chapter title format is
% too ugly. Not mentioning that I need to number chapter label in Roman style,
% but use arabic style in section label, i.e. doing something like this:
%     (chapter) II. Related Work
%     (section)     2.1 brabra
% Besides, generally, Roman style numbering is reserved for 'parts' in a book.
% Therefore, I made my own way. :)
%
%  \titleformat{\chapter}[block]% (place label and title body at the same line)
%  {\centering\Huge\bfseries}%
%  {\Roman{chapter}.\hspace{0.5em}}%
%  {0em}{}%
%  \fi

% Set the spacing before and after chapter label/title
%   {type}{left}{before seperation}{after seperation}
\titlespacing*{\chapter}{0em}{-40pt}{*6}

%-------------------------------------------------------------------------------
% Watermark
%-------------------------------------------------------------------------------

% Set the source of watermark
\newcommand\BackgroundPicture{%
\ifTHESISOPTIONwatermark
% for draft mode: print "DRAFT"
  \ifTHESISOPTIONdraft
    \setlength{\@tempdimb}{.5\paperwidth}%
    \setlength{\@tempdimc}{.5\paperheight}%
    \setlength{\unitlength}{1pt}%
    \put(\strip@pt\@tempdimb,\strip@pt\@tempdimc){%
    \makebox(0,0){\rotatebox{45}{\textcolor[gray]{0.75}%
      {\fontsize{6cm}{6cm}\selectfont{DRAFT}}}}%
    }%
  \fi
% for final mode: print the watermark specified by \watermark{}
  \ifTHESISOPTIONfinal
    \begin{tikzpicture}%
      \node[minimum width=\paperwidth,minimum height=\paperheight,opacity=1.0]%
        {\includegraphics[width=1.0\textwidth]{\@watermark}};%
    \end{tikzpicture}%
  \fi
\fi
}

% Update \cleardoublepage to handle watermark
%
%   \chapter{} implicity calls \cleardoublepage first, then starts to print
% chapter title and contents
\let\oldcleardoublepage\cleardoublepage
\renewcommand{\cleardoublepage}{%
  % Remove watermark if previous page is a blank even page in twoside mode.
  \newpage
  \ClearShipoutPicture
  \oldcleardoublepage
  % Add watermark
  \AddToShipoutPicture{\BackgroundPicture}%
}

%-------------------------------------------------------------------------------
% Commands
%-------------------------------------------------------------------------------

% Change to uppercase of roman number
\newcommand{\RNum}[1]{\uppercase\expandafter{\romannumeral #1\relax}}

% Change margin of a period
%% \changemargin
\def\changemargin#1#2{\list{}{\rightmargin#2\leftmargin#1}\item[]}
%% \endchangemargin
\let\endchangemargin=\endlist 

% Covert 'A' to 1, 'B' to 2, ...
%TODO
%   This is a workaround to show '附錄一' in the chapter label but 'A.1' in the
% section label of an appendix, rather than showing '1.1', which conflicts with
% the section label of a regular chapter. Hope someone can fix this in a smarter
% way.
\DeclareRobustCommand{\xCJKalphatozhnum}[1]{%
  \ifnum\strcmp{#1}{A} = 0 一 \else
  \ifnum\strcmp{#1}{B} = 0 二 \else
  \ifnum\strcmp{#1}{C} = 0 三 \else
  \ifnum\strcmp{#1}{D} = 0 四 \else
  \ifnum\strcmp{#1}{E} = 0 五 \else
  \ifnum\strcmp{#1}{F} = 0 六 \else
  \ifnum\strcmp{#1}{G} = 0 七 \else
  \ifnum\strcmp{#1}{H} = 0 八 \else
  \ifnum\strcmp{#1}{I} = 0 九 \else
  \ifnum\strcmp{#1}{J} = 0 十 \else
  \ifnum\strcmp{#1}{K} = 0 十一 \else
  \ifnum\strcmp{#1}{L} = 0 十二 \else
  \ifnum\strcmp{#1}{M} = 0 十三 \else
  \ifnum\strcmp{#1}{N} = 0 十四 \else
  \ifnum\strcmp{#1}{O} = 0 十五 \else
  \ifnum\strcmp{#1}{P} = 0 十六 \else
  \ifnum\strcmp{#1}{Q} = 0 十七 \else
  \ifnum\strcmp{#1}{R} = 0 十八 \else
  \ifnum\strcmp{#1}{S} = 0 十九 \else
  \ifnum\strcmp{#1}{T} = 0 二十 \else 零%
  \fi\fi\fi\fi\fi\fi\fi\fi\fi\fi\fi\fi\fi\fi\fi\fi\fi\fi\fi\fi
}

%-------------------------------------------------------------------------------
% Bibliography
%-------------------------------------------------------------------------------

% A wraper to add Bibliography to "Table of Contents"
\newcommand{\addBibToContents}{%
  \cleardoublepage
  \phantomsection
  \addcontentsline{toc}{chapter}{\textbf{\@bibtitle}}%
}

% Configure the name of References/Bibliography
%\renewcommand{\bibname}{\makebox[5.5em][s]{\@bibtitle}}
\renewcommand{\bibname}{%
  \vspace{-1em}% Adjust space above the top line
  \rule{\textwidth}{1.1pt}\\% Thicker top line
  \vspace{-0.8em}% Space between top line and the title
  \makebox[5.5em][c]{\@bibtitle}\\% Title of the bibliography
  \vspace{-1.4em}% Space between the title and the bottom line
  \rule{\textwidth}{1.1pt}% Thicker bottom line
  \vspace{1em}% Adjust space below the bottom line
}


%-------------------------------------------------------------------------------
% Algortithms
%-------------------------------------------------------------------------------

% Change the numbering style of algorithms to [chapter].[algorithm]
%   Note that: you need to use \caption before \label
\renewcommand{\thealgorithm}{\arabic{chapter}.\arabic{algorithm}}

%-------------------------------------------------------------------------------
% Appendicies
%-------------------------------------------------------------------------------

% A wraper to reset the style of appendicies when 'zh' option is set
\newcommand{\addAppxToContents}{%
% Hide section, subsection from ToC
\addtocontents{toc}{\protect\setcounter{tocdepth}{0}}
\ifTHESISOPTIONzh
  % Set appendix numbering to Chiese style in ToC
  \titlecontents{chapter}[0pt]{}%
  {\bfseries 附錄\xCJKalphatozhnum{\thecontentslabel}\quad}%
  {}{\cftdotfill{\cftdotsep}\contentspage}%

  % Set appendix title to Chinese style
  \titleformat{\chapter}[block]% (place label and title body at the same line)
  {\centering\Huge\bfseries}%
  {附錄\xCJKalphatozhnum{\thechapter}\quad}% (X、 ...)
  {0em}{}%
\else
  % Format appendix title shown in ToC
  \titlecontents{chapter}[0pt]{}%
  {\bfseries \appendixname\hspace{0.5em}\thecontentslabel\hspace{0.5em}}%
  {}{\cftdotfill{\cftdotsep}\contentspage}%
\fi
}

%-------------------------------------------------------------------------------
% Figures
%-------------------------------------------------------------------------------

% Changing the format of subscription for reference
\renewcommand\thesubfigure{ (\alph{subfigure})}

%-------------------------------------------------------------------------------
% Cover Page
%-------------------------------------------------------------------------------

\def\coverpage
{
  \thispagestyle{empty}%
% University, institute, and title
  \begin{center}
    % \Large
    % University
    \fontsize{18}{18}\selectfont{\@universityzh}\\
    % Institute
    \fontsize{18}{18}\selectfont{\@institutezh}\\
    % Thesis type
    \fontsize{18}{18}\selectfont{\@thesistypezh}\\
    \ifTHESISOPTIONdraft
      %\makebox[2cm][s]{\textbf{\textsf{初稿}}}\\
      \fontsize{18}{15}{初稿}\\
    \fi
    \vspace{1.5\baselineskip}
    
    \fontsize{14}{18}\selectfont{\@institute}\\
    \fontsize{16}{18}\selectfont{\@university}\\
    \fontsize{16}{18}\selectfont{\@thesistype}\\
    \vspace{2\baselineskip} % set single spacing

    % Chinese title
    \fontsize{18}{18}\selectfont{\@titlezh}\\
    \vspace{0.1\baselineskip}
    % English title
    \fontsize{18}{18}\selectfont{\@title}\\
    \vspace{2\baselineskip} % set single spacing
  
% Author & advisors
  %\begin{flushleft}%
    \singlespacing
    \fontsize{18}{18}\selectfont
    \begin{center}
    \begin{tabular}{c}%
    % Author
      {研究生\ ： } {\@authorzh \ (\@author)} \vspace{1em}\\%
    % Advisor
      {指導教授\ ： }{\@advisorzh \ (\@advisor)} \vspace{1em}\\%
    % Co-Advisor A
      \ifx \@coadvisorAzh \@empty \else
        {\raggedright \@coadvisorAzh(\@coadvisorA)} \vspace{1em}\\%
      \fi
    % Co-Advisor B
      \ifx \@coadvisorBzh \@empty \else
        {\@coadvisorBzh(\@coadvisorB)} \vspace{1em}\\%
      \fi
    \end{tabular}%
    \end{center}
  %\end{flushleft}
  % Submission date in Chinese
  \vspace{1.0cm}
  
  \fontsize{18}{27}\Large{\@nation} \Large{\@yearmonth}\\
  \LARGE{\@degreemonth} \ \LARGE{\@degreeyear} \\
  \end{center}
}

%-------------------------------------------------------------------------------
% Title Page
%-------------------------------------------------------------------------------

\def\titlepage
{
  \cleardoublepage
  % \ClearShipoutPicture  % remove watermark in this page
  \thispagestyle{empty}
% Chines & English titles
  \begin{center}
    \singlespacing\Large
    \@titlezh\\
    \vspace{0.25\baselineskip}
    \@title\\
    \vspace{0.25\baselineskip}
  \end{center}
% Author name and advisor name in Chinese and English
  \begin{flushleft}
    \singlespacing
    \setlength{\tabcolsep}{0.25em}
  % Chinese name
    \begin{tabular}{rl}%
      \large{\makebox[4em][c]{研究生}：}&\large{\@authorzh}\vspace{0.1em}\\%
      \large{指導教授：}&{\large{\@advisorzh}\,博士}\\%
      \ifx \@coadvisorAzh \@empty \else
        &{\large{\@coadvisorAzh}}\\%
      \fi
      \ifx \@coadvisorBzh \@empty \else
        &{\large{\@coadvisorBzh}}\\%
      \fi
    \end{tabular}%
    \hfill
  % English name
    \begin{tabular}{ll}%
      \large{Student:}&{\large{\@authorlastfirst}}\vspace{0.5em}\\%
      \large{Advisor:}&{\large{Dr. \@advisorlastfirst}}\\%
      \ifx \@coadvisorA \@empty \else
        &{Dr. \large{\@coadvisorA}}\\%
      \fi
      \ifx \@coadvisorB \@empty \else
        &{\large{\@coadvisorB}}\\%
      \fi
    \end{tabular}
  \end{flushleft}
  \vfill
% University & institute & thesis type in Chinese
  \begin{center}
    \large\@universityzh \vspace{-0.5em}\\
    \large\@institutezh \vspace{-0.5em}\\
    \ifTHESISOPTIONdraft
      \large\@thesistypezh \ 初稿\\
    \else
      \large\@thesistypezh\\
    \fi
    \vfill
% Submission description in English
    \ifTHESISOPTIONdraft
      \centerline{{A Thesis Draft}} \vspace{-1.0em}%
    \else
      \centerline{{A Thesis}} \vspace{-1.0em}%
    \fi
    Submitted to {\@institute} \vspace{-1.0em}\\
    \@college \vspace{-1.0em}\\
    \@university \vspace{-1.0em}\\
    in partial Fulfilment of the Requirements \vspace{-1.0em}\\
    for the Degree of \vspace{-1.0em}\\
    \@degree \vspace{-1.0em}\\
    in \vspace{-1.0em}\\
    \@field \vspace{-1.0em} \\
    \vspace{\baselineskip}
    \vfill
% Submission date and location
    {{\@degreemonth} {\@degreeyear}}\\
    \@location\\
    \vfill
    \Large{\@nation} \Large{\@yearmonth}
  \end{center}
}

%-------------------------------------------------------------------------------
% Authorization Page
%-------------------------------------------------------------------------------

\def\authzpage{
  \cleardoublepage
  % \ClearShipoutPicture  % remove watermark in this page
  \thispagestyle{empty}
  \phantomsection
  \null\newpage
}

%-------------------------------------------------------------------------------
% Chinese Approval Page
%-------------------------------------------------------------------------------

\def\approvalzhpage{
  \cleardoublepage
  % \ClearShipoutPicture  % remove watermark in this page
  \thispagestyle{empty}
  \phantomsection
  \null\newpage
}

%-------------------------------------------------------------------------------
% English Approval Page
%-------------------------------------------------------------------------------

\def\approvalenpage{
  \cleardoublepage
  % \ClearShipoutPicture  % remove watermark in this page
  \thispagestyle{empty}
  \phantomsection
  \null\newpage
}

%-------------------------------------------------------------------------------
% Copyright Page
%-------------------------------------------------------------------------------

\def\copyrightpage{
  \cleardoublepage
  % \ClearShipoutPicture  % remove watermark in this page
  \thispagestyle{empty}
  \rule[0pt]{0pt}{0pt} \\
  \vspace{2.5in}
  \rule[0pt]{0pt}{0pt} \\
  \begin{center}
    \copyright {\@degreeyear} - {\@author}\\
    \vspace{0.5\baselineskip}
    All rights reserved.\\
  \end{center}
}

%-------------------------------------------------------------------------------
% \maketitle Redefinition
%-------------------------------------------------------------------------------

\def\maketitle{{
\ifTHESISOPTIONreview\else
% Cover page
  \coverpage


% Title page
  \titlepage
  
% Ack page
  \input{ack/ack}
  
% Authorization page
%  \authzpage

% Set page numbering to 'roman' (i, ii, iii, ...)
  \frontmatter
  
% Chinese approval page
%  \approvalzhpage

% English approval page
%  \approvalenpage

% Copyright page (final mode only)
  %\ifTHESISOPTIONfinal
  %  \copyrightpage
  %\fi
\fi
}}

%-------------------------------------------------------------------------------
% Chinese Abstract
%-------------------------------------------------------------------------------

% Page layout of Chinese abstract
\def\abszhpage
{
  \cleardoublepage
  % \ClearShipoutPicture  % remove watermark in this page
  % Reserve front pages for 授權書 + 中/英審定書 in final mode
  \ifTHESISOPTIONfinal
    \setcounter{page}{\the\numexpr\@reservedfrontpages+\arabic{page}\relax}
  \fi
  \phantomsection
  \addcontentsline{toc}{chapter}{\textbf{摘要}}
  \begin{center}
    \singlespacing
% Thesis title
    {\Large \bf \@titlezh}\\
    \vspace{\baselineskip}
% Author and advisors
    \begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}lr}%
      \setlength{\tabcolsep}{0.25em}%
  % Author
      \begin{tabular}{rl}%
        \large{學生：}&{\large{\@authorzh}}\\%
      \end{tabular}&%
      \setlength{\tabcolsep}{0.25em}%
      \begin{tabular}{rlc}%
  % Advisor
        \large{指導教授：}&{\large{\@advisorzh}}&{\large{博士}}\\%
  % Co-advisor A
        \ifx \@coadvisorAzh \@empty \else
          &{\large{\@coadvisorAzh}}&{\large{博士}}\\%
        \fi
  % Co-advisor B
        \ifx \@coadvisorBzh \@empty \else
          &{\large{\@coadvisorBzh}}&{\large{博士}}\\%
        \fi
      \end{tabular}\\%
    \end{tabular*}\\
% Institute and university name
    \vspace{0.5\baselineskip}
    \large{\@universityzh}\\
    \large{\@institutezh}\\
    \vspace{\baselineskip}
% Abstract title
    \Large{\textbf{摘\qquad 要}}\\
  \end{center}
}

% New environment for Chinese Abstract
\ifTHESISOPTIONreview
  \excludecomment{abstractzh}
\else
  \newenvironment{abstractzh}{%
    \abszhpage
    \par % start a new paragraph and force the first line being indented
  }{}
\fi

%-------------------------------------------------------------------------------
% English Abstract
%-------------------------------------------------------------------------------

% Page layout of English abstract
\def\absenpage
{
  \cleardoublepage
  \phantomsection
  \addcontentsline{toc}{chapter}{\textbf{Abstract}}
  \begin{center}
    \singlespacing
% Thesis title
    {\Large \bf \@title}\\
    \vspace{\baselineskip}
% Author and advisors
    \begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}lr}%
      \setlength{\tabcolsep}{0.25em}%
  % Author
      \begin{tabular}{rl}%
        \large{Student:}&{\large{\@authorlastfirst}}\\%
      \end{tabular}&%
      \setlength{\tabcolsep}{0.25em}%
      \begin{tabular}{rl}%
  % Advisor
        \large{Advisor:}&{\large{Dr. \@advisorlastfirst}}\\%
  % Co-advisor A
        \ifx \@coadvisorA \@empty \else
          &{\large{Dr. \@coadvisorA}}\\%
        \fi
  % Co-advisor B
        \ifx \@coadvisorB \@empty \else
          &{\large{Dr. \@coadvisorB}}\\%
        \fi
      \end{tabular}\\%
    \end{tabular*}\\
% Institue and university name
    \vspace{0.5\baselineskip}
    \large{\@institute}\\
    \large{\@university}\\
    \vspace{\baselineskip}
% Abstract title
    \Large{\textbf{Abstract}}\\
  \end{center}
}

% New environment for English abstract
\ifTHESISOPTIONreview
  \excludecomment{abstract}
\else
  \newenvironment{abstract}{%
    \absenpage
    \par % start a new paragraph and force the first line being indented
  }{}
\fi

%-------------------------------------------------------------------------------
% Acknowledgement Page
%-------------------------------------------------------------------------------

\def\ackpage
{
  \cleardoublepage
  % \ClearShipoutPicture  % remove watermark in this page
  \phantomsection
  % \addcontentsline{toc}{chapter}{\textbf{\@acktitle}}
  \begin{center}
    \ifTHESISOPTIONzh
      {\LARGE \bf \makebox[3em][s]{\@acktitle}}\\
    \else
      {\LARGE \bf \@acktitle}\\
    \fi
  \end{center}
}

\ifTHESISOPTIONfinal
  \newenvironment{acknowledgement}{%
    \ackpage
    \par % start a new paragraph and force the first line being indented
  }{}
\else
  \excludecomment{acknowledgement}
\fi

%-------------------------------------------------------------------------------
% Deidication Page
%-------------------------------------------------------------------------------

\ifTHESISOPTIONfinal
  \ifTHESISOPTIONphd
    \newenvironment{dedication}{%
    \cleardoublepage
    \ClearShipoutPicture  % remove watermark in this page
    \thispagestyle{empty}%
    \vspace*{6.6cm}
    \begin{center}
    }{%
    \end{center}
    }
  \else
    \excludecomment{dedication}
  \fi
\else
  \excludecomment{dedication}
\fi

%-------------------------------------------------------------------------------
% Curriculum Vitae Page
%-------------------------------------------------------------------------------

\ifTHESISOPTIONreview
  \excludecomment{vita}
\else\ifTHESISOPTIONphd
  \newenvironment{vita}{%
    \cleardoublepage
    \phantomsection
    \addcontentsline{toc}{chapter}{\textbf{\@cvtitle}}
    \ifTHESISOPTIONzh
      \chapter*{\makebox[3em][s]{\@cvtitle}}
    \else
      \chapter*{\@cvtitle}
    \fi
  }{}
\else
  \excludecomment{vita}
\fi\fi

%-------------------------------------------------------------------------------
% Publications Page
%-------------------------------------------------------------------------------

\ifTHESISOPTIONreview
  \excludecomment{publications}
\else\ifTHESISOPTIONphd
  \newenvironment{publications}{%
    \cleardoublepage
    \phantomsection
    \addcontentsline{toc}{chapter}{\textbf{\@loptitle}}
    \ifTHESISOPTIONzh
      \chapter*{\makebox[5.5em][s]{\@loptitle}}
    \else
      \chapter*{\@loptitle}
    \fi
  }{}
\else
  \excludecomment{publications}
\fi\fi

\endinput
