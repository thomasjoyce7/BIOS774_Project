-- Flowing publication layout. Figure assets and font sizes remain unchanged.
function Table(el)
  local n=#el.colspecs
  local text=pandoc.utils.stringify(el):lower()
  local widths=nil
  if text:find('analytical task / origin',1,true) then widths={.20,.20,.27,.33}
  elseif text:find('capability origin',1,true) then widths={.22,.25,.53}
  elseif n==2 then widths={.27,.73}
  elseif text:find('scientific role',1,true) then widths={.20,.20,.60}
  elseif n==3 then widths={.44,.28,.28}
  elseif n==4 then widths={.40,.20,.20,.20}
  elseif n==5 then widths={.32,.20,.16,.16,.16}
  elseif n==6 then widths={.20,.22,.145,.145,.145,.145}
  elseif n==7 then widths={.25,.10,.13,.13,.13,.13,.13}
  end
  if widths then for i=1,n do el.colspecs[i][2]=widths[i] end end
  if text:find('epoch cap',1,true) or text:find('pooled numerical imputation errors',1,true) then
    return {pandoc.RawBlock('latex','\\reportkeep{100pt}'),el}
  end
  if text:find('pooled categorical imputation accuracy',1,true) then
    return {pandoc.RawBlock('latex','\\reportkeep{160pt}'),el}
  end
  -- Let longtables break naturally between rows and repeat their headers.
  return el
end

function Div(el)
  if el.classes:includes('api-excerpt') then return el.content end
end

function Header(el)
  -- LaTeX section headings already protect their following text. Avoid the
  -- legacy stretch-glue reservation, which conflicts with deferred floats.
  return el
end

function Para(el)
  if #el.content==1 and el.content[1].t=='Image' then
    local img=el.content[1]
    if img.title:sub(1,4)=='fig:' then
      -- A minipage is one ordinary page-flow box. It avoids the competing
      -- longtable/float output routines and keeps the caption with its image.
      local caption=pandoc.List({pandoc.RawInline('latex','\\captionof{figure}{')})
      caption:extend(img.caption)
      caption:insert(pandoc.RawInline('latex','}'))
      img.title=''
      return {pandoc.RawBlock('latex','\\par\\noindent\\begin{minipage}{\\linewidth}\\centering'),
              pandoc.Para({img}),pandoc.Plain(caption),pandoc.RawBlock('latex','\\end{minipage}\\par\\smallskip')}
    end
  end
end
