-- Shared publication layout; used only by the opt-in evidence renderer.
function Table(el)
  local n = #el.colspecs
  -- stringify works with both the tuple-style Pandoc 2 head and Pandoc 3.
  local first = pandoc.utils.stringify(el):lower()
  local widths = nil
  if first:find('capability origin',1,true) then widths={.22,.25,.53}
  elseif n==2 then widths={.27,.73}
  elseif first:find('scientific role',1,true) then widths={.20,.20,.60}
  elseif n==3 then widths={.44,.28,.28}
  elseif n==4 then widths={.40,.20,.20,.20}
  elseif n==5 then widths={.32,.20,.16,.16,.16}
  elseif n==6 then widths={.20,.22,.145,.145,.145,.145}
  elseif n==7 then widths={.25,.10,.13,.13,.13,.13,.13}
  end
  if widths then for i=1,n do el.colspecs[i][2]=widths[i] end end
  local body=el.bodies and el.bodies[1]
  local rows=body and (body.body or body[4])
  if rows and #rows<=4 and not first:find('capability origin',1,true) then
    return {pandoc.RawBlock('latex','\\reportneedspace{'..(65+#rows*25)..'pt}'),el}
  end
  return el
end

function Div(el)
  if el.classes:includes('api-excerpt') then
    local blocks=pandoc.List({pandoc.RawBlock('latex','\\reportneedspace{65pt}')})
    blocks:extend(el.content)
    return blocks
  end
end

function Header(el)
  return {pandoc.RawBlock('latex','\\reportneedspace{'..(el.level==1 and '85' or '55')..'pt}'),el}
end
