% ieeelite.bst -- a small IEEE-like bibliography style for this report.
%
% Written for this repository: IEEEtran.bst is not in the offline Tectonic cache (plain.bst is the only cached style),
% and nothing is downloaded. Entries are numbered in citation order and printed in the IEEE manner: initials and
% surnames (more than six authors: the first one, then "et al."), the title in quotes (a comma inside the closing
% quote, none after a title that ends in a question mark), the venue in italics, then volume, number, place,
% publisher, year, pages and DOI, separated by commas (a conference paper: the place of the meeting, then the
% publisher of its proceedings, in IEEEtran's order); a web page or a repository then gives the date it was read
% ("Accessed: ...", its note) and "[Online]. Available:" its URL, with no full stop after the URL. A DOI is a link to
% https://doi.org/; DOIs and URLs are printed with main.tex's \doiurl and \refurl, which break them only at sensible
% points. Titles are printed as the .bib file writes them (no case change). Entry types: article, inproceedings
% (conference), misc (techreport, manual, unpublished), book.

ENTRY
  { address author booktitle doi howpublished journal note number pages publisher title url volume year }
  {}
  {}

INTEGERS { output.state before.all mid.sentence after.quote after.sentence entry.count }

STRINGS { s t }

FUNCTION {init.state.consts}
{ #0 'before.all :=
  #1 'mid.sentence :=
  #2 'after.quote :=
  #3 'after.sentence :=
}

% Write the previous item with the separator that the state asks for, then leave the new item on the stack.
FUNCTION {output.nonnull}
{ 's :=
  output.state mid.sentence =
    { ", " * write$ }
    { output.state after.quote =
        { " " * write$ }
        { output.state after.sentence =
            { add.period$ " " * write$ }
            { write$ }
          if$
        }
      if$
      mid.sentence 'output.state :=
    }
  if$
  s
}

FUNCTION {output}
{ duplicate$ empty$
    'pop$
    'output.nonnull
  if$
}

FUNCTION {new.sentence}
{ output.state mid.sentence =
    { after.sentence 'output.state := }
    'skip$
  if$
}

FUNCTION {output.bibitem}
{ newline$
  "\bibitem{" write$
  cite$ write$
  "}" write$
  newline$
  ""
  before.all 'output.state :=
}

% The entry's final full stop, except after a URL (the last item of every entry that has one), as IEEE prints it.
FUNCTION {fin.entry}
{ url empty$
    'add.period$
    'skip$
  if$
  write$
  newline$
}

FUNCTION {emphasize}
{ duplicate$ empty$
    { pop$ "" }
    { "\emph{" swap$ * "}" * }
  if$
}

INTEGERS { nameptr namesleft numnames }

FUNCTION {format.names}
{ 's :=
  s num.names$ 'numnames :=
  numnames #6 >
    { s #1 "{f.~}{vv~}{ll}{, jj}" format.name$ " \emph{et~al.}" * }
    { #1 'nameptr :=
      numnames 'namesleft :=
        { namesleft #0 > }
        { s nameptr "{f.~}{vv~}{ll}{, jj}" format.name$ 't :=
          nameptr #1 >
            { namesleft #1 >
                { ", " * t * }
                { numnames #2 >
                    { "," * }
                    'skip$
                  if$
                  t "others" =
                    { " \emph{et~al.}" * }
                    { " and " * t * }
                  if$
                }
              if$
            }
            't
          if$
          nameptr #1 + 'nameptr :=
          namesleft #1 - 'namesleft :=
        }
      while$
    }
  if$
}

FUNCTION {format.authors}
{ author empty$
    { "" }
    { author format.names }
  if$
}

% The title in double quotes with the comma inside them, as IEEE writes it, but no comma after a title that already ends
% in a question mark, an exclamation mark or a full stop (add.period$ then leaves it as it is: IEEEtran.bst's rule);
% the next item follows after a space.
FUNCTION {output.title.quoted}
{ title empty$
    'skip$
    { title add.period$ title =
        { "``" title * "''" * }
        { "``" title * ",''" * }
      if$
      output.nonnull
      after.quote 'output.state :=
    }
  if$
}

FUNCTION {format.volume}
{ volume empty$ { "" } { "vol.~" volume * } if$ }

FUNCTION {format.number}
{ number empty$ { "" } { "no.~" number * } if$ }

FUNCTION {format.pages}
{ pages empty$ { "" } { "pp.~" pages * } if$ }

% A DOI as a link to https://doi.org/ (the bare DOI would be a relative link, which a viewer opens as a file); before
% it, main.tex's \refsep, a word space or a ragged line end.
FUNCTION {format.doi}
{ doi empty$
    { "" }
    { "doi:\refsep\href{https://doi.org/" doi * "}{\doiurl{" * doi * "}}" * }
  if$
}

% "[Online]" in a box, so that it is never hyphenated; \refsep before the URL, as before a DOI.
FUNCTION {format.url}
{ url empty$
    { "" }
    { "[\mbox{Online}]. Available:\refsep\href{" url * "}{\refurl{" * url * "}}" * }
  if$
}

FUNCTION {article}
{ output.bibitem
  format.authors output
  output.title.quoted
  journal emphasize output
  format.volume output
  format.number output
  format.pages output
  year output
  format.doi output
  note output
  new.sentence
  format.url output
  fin.entry
}

FUNCTION {inproceedings}
{ output.bibitem
  format.authors output
  output.title.quoted
  booktitle empty$
    'skip$
    { "in " booktitle emphasize * output }
  if$
  format.volume output
  format.number output
  address output
  publisher output
  year output
  format.pages output
  format.doi output
  note output
  new.sentence
  format.url output
  fin.entry
}

% A web page, a repository, a model or a preprint: the note (the date the page was read, "Accessed: ...") is a
% sentence of its own, as IEEE prints it.
FUNCTION {misc}
{ output.bibitem
  format.authors output
  output.title.quoted
  howpublished output
  year output
  format.doi output
  new.sentence
  note output
  new.sentence
  format.url output
  fin.entry
}

FUNCTION {book}
{ output.bibitem
  format.authors output
  title emphasize output
  address output
  publisher output
  year output
  format.doi output
  new.sentence
  format.url output
  fin.entry
}

FUNCTION {conference} { inproceedings }

FUNCTION {techreport} { misc }

FUNCTION {manual} { misc }

FUNCTION {unpublished} { misc }

FUNCTION {default.type} { misc }

READ

FUNCTION {init.count}
{ #0 'entry.count := }

FUNCTION {count.entry}
{ entry.count #1 + 'entry.count := }

EXECUTE {init.count}

ITERATE {count.entry}

FUNCTION {begin.bib}
{ preamble$ empty$
    'skip$
    { preamble$ write$ newline$ }
  if$
  "\begin{thebibliography}{" entry.count int.to.str$ * "}" * write$ newline$
}

EXECUTE {begin.bib}

EXECUTE {init.state.consts}

ITERATE {call.type$}

FUNCTION {end.bib}
{ newline$
  "\end{thebibliography}" write$ newline$
}

EXECUTE {end.bib}
