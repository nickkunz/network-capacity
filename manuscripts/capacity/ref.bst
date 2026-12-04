%% PNAS-style BibTeX style file (ref.bst)
ENTRY
  { accessed
    address
    author
    booktitle
    chapter
    deposited
    doi
    edition
    editor
    howpublished
    institution
    journal
    key
    month
    note
    number
    organization
    pages
    publisher
    school
    series
    shortjournal
    title
    type
    url
    volume
    year
  }
  {}
  { label }

INTEGERS { nameptr namesleft numnames multiresult number.label longest.label.width }
STRINGS { s t longest.label }

FUNCTION {not}
{   { #0 }
    { #1 }
  if$
}

FUNCTION {and}
{   'skip$
    { pop$ #0 }
  if$
}

FUNCTION {or}
{   { pop$ #1 }
    'skip$
  if$
}

FUNCTION {field.or.null}
{ duplicate$ empty$
    { pop$ "" }
    'skip$
  if$
}

FUNCTION {emphasize}
{ duplicate$ empty$
    { pop$ "" }
    { "\emph{" swap$ * "}" * }
  if$
}

FUNCTION {boldface}
{ duplicate$ empty$
    { pop$ "" }
    { "\textbf{" swap$ * "}" * }
  if$
}

FUNCTION {output.bibitem}
{ newline$
  "\bibitem{" write$
  cite$ write$
  "}" write$
  newline$
}

FUNCTION {fin.entry}
{ add.period$
  write$
  newline$
}

FUNCTION {format.names}
{ 's :=
  s num.names$ 'numnames :=
  numnames #5 >
    { s #1 "{f.~}{vv~}{ll}{ jj}" format.name$ " \emph{et~al.}" * }
    { #1 'nameptr :=
      numnames 'namesleft :=
      ""
        { namesleft #0 > }
        { s nameptr "{f.~}{vv~}{ll}{ jj}" format.name$ 't :=
          nameptr #1 >
            { t "others" =
                { " \emph{et~al.}" * }
                { ", " * t * }
              if$
            }
            { pop$ t }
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

FUNCTION {format.journal}
{ shortjournal empty$
    { journal field.or.null }
    { shortjournal }
  if$
  emphasize
}

FUNCTION {n.dashify}
{ 't :=
  ""
    { t empty$ not }
    { t #1 #1 substring$ "-" =
        { t #1 #2 substring$ "--" = not
            { "--" *
              t #2 global.max$ substring$ 't :=
            }
            {   { t #1 #1 substring$ "-" = }
                { "-" *
                  t #2 global.max$ substring$ 't :=
                }
              while$
            }
          if$
        }
        { t #1 #1 substring$ *
          t #2 global.max$ substring$ 't :=
        }
      if$
    }
  while$
}

FUNCTION {multi.page.check}
{ 't :=
  #0 'multiresult :=
    { multiresult not
      t empty$ not
      and
    }
    { t #1 #1 substring$
      duplicate$ "-" =
      swap$ duplicate$ "," =
      swap$ "+" =
      or or
        { #1 'multiresult := }
        { t #2 global.max$ substring$ 't := }
      if$
    }
  while$
  multiresult
}

FUNCTION {format.pages.pp}
{ pages empty$
    { "" }
    { pages multi.page.check
        { "pp.~" pages n.dashify * }
        { "p.~" pages * }
      if$
    }
  if$
}

FUNCTION {article}
{ output.bibitem
  format.authors
  duplicate$ empty$
    'pop$
    { ", " * write$ }
  if$
  title "t" change.case$ add.period$ " " *
  format.journal *
  volume empty$
    { pages empty$
        'skip$
        { " " * pages n.dashify * }
      if$
    }
    { " " * volume boldface *
      pages empty$
        'skip$
        { ", " * pages n.dashify * }
      if$
    }
  if$
  year empty$
    'skip$
    { " (" * year * ")" * }
  if$
  fin.entry
}

FUNCTION {book}
{ output.bibitem
  format.authors
  duplicate$ empty$
    'pop$
    { ", " * write$ }
  if$
  title emphasize
  " (" *
  publisher field.or.null *
  edition empty$
    'skip$
    { ", ed.~" * edition * }
  if$
  year empty$
    'skip$
    { ", " * year * }
  if$
  ")" *
  fin.entry
}

FUNCTION {inproceedings}
{ output.bibitem
  format.authors
  duplicate$ empty$
    'pop$
    { ", " * write$ }
  if$
  "``" title "t" change.case$ * "'' in " *
  booktitle emphasize *
  year empty$
    'skip$
    { " (" * year * ")" * }
  if$
  volume empty$
    'skip$
    { ", vol.~" * volume * }
  if$
  pages empty$
    'skip$
    { ", " * format.pages.pp * }
  if$
  fin.entry
}

FUNCTION {misc}
{ output.bibitem
  format.authors
  duplicate$ empty$
    'pop$
    { ", " * write$ }
  if$
  type field.or.null "preprint" =
    { title "t" change.case$ add.period$ " " *
      howpublished emphasize * " [Preprint]" *
      year empty$
        'skip$
        { " (" * year * ")" * }
      if$
      add.period$
      url empty$
        'skip$
        { " \url{" * url * "}" * }
      if$
      accessed empty$
        'skip$
        { " (Accessed " * accessed * ")" * }
      if$
    }
    { type field.or.null "software" =
        { title add.period$
          howpublished empty$
            'skip$
            { " " * howpublished * add.period$ }
          if$
          url empty$
            'skip$
            { " \url{" * url * "}" * add.period$ }
          if$
          deposited empty$
            'skip$
            { " Deposited " * deposited * }
          if$
        }
        { title add.period$
          howpublished empty$
            'skip$
            { " " * howpublished * add.period$ }
          if$
          year empty$
            'skip$
            { " (" * year * ")" * add.period$ }
          if$
          url empty$
            'skip$
            { " \url{" * url * "}" * }
          if$
          note empty$
            'skip$
            { ". " * note * }
          if$
        }
      if$
    }
  if$
  fin.entry
}

FUNCTION {default.type} { misc }

READ

FUNCTION {initialize.longest.label}
{ "" 'longest.label :=
  #1 'number.label :=
  #0 'longest.label.width :=
}

FUNCTION {longest.label.pass}
{ number.label int.to.str$ 'label :=
  number.label #1 + 'number.label :=
  label width$ longest.label.width >
    { label 'longest.label :=
      label width$ 'longest.label.width :=
    }
    'skip$
  if$
}

EXECUTE {initialize.longest.label}

ITERATE {longest.label.pass}

FUNCTION {begin.bib}
{ preamble$ empty$
    'skip$
    { preamble$ write$ newline$ }
  if$
  "\begin{thebibliography}{" longest.label * "}" * write$ newline$
}

EXECUTE {begin.bib}

ITERATE {call.type$}

FUNCTION {end.bib}
{ newline$
  "\end{thebibliography}" write$ newline$
}

EXECUTE {end.bib}
